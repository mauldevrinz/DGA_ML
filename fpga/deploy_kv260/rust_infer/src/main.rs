use std::env;
use std::fs::OpenOptions;
use std::io::{self, Read};
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::ptr;
use std::thread;
use std::time::{Duration, Instant};

const MAP_SHARED: i32 = 0x01;
const PROT_READ: i32 = 0x01;
const PROT_WRITE: i32 = 0x02;
const MAP_FAILED: *mut u8 = !0usize as *mut u8;

extern "C" {
    fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut u8;
    fn munmap(addr: *mut u8, len: usize) -> i32;
}

fn pl_addr(model: &str) -> Option<i64> {
    match model {
        "SNN" => Some(0xA000_0000),
        "RF" => Some(0xA001_0000),
        "SVM" => Some(0xA002_0000),
        _ => None,
    }
}

fn infer_snn_ps(weights_path: &Path, input: &str) -> Result<(usize, [f32; 3]), String> {
    let txt = std::fs::read_to_string(weights_path).map_err(|e| format!("read weights: {}", e))?;
    let mut jidx = 0;
    let v = parse_jval(txt.as_bytes(), &mut jidx)?;
    let mean: Vec<f32> = v.get("mean").and_then(|x| x.as_array()).ok_or("mean")?.iter().map(|x| x.as_f64().unwrap_or(0.0) as f32).collect();
    let scale: Vec<f32> = v.get("scale").and_then(|x| x.as_array()).ok_or("scale")?.iter().map(|x| x.as_f64().unwrap_or(1.0) as f32).collect();
    let t_steps = v.get("T").and_then(|x| x.as_u64()).ok_or("T")? as usize;
    let beta = v.get("beta").and_then(|x| x.as_f64()).ok_or("beta")? as f32;
    let layers = v.get("layers").and_then(|x| x.as_array()).ok_or("layers")?;
    if layers.len() < 2 { return Err("expected 2 layers".into()); }
    let w1_rows = layers[0].get("w").and_then(|x| x.as_array()).ok_or("w1")?;
    let mut w1 = Vec::with_capacity(8 * 22);
    for r in w1_rows {
        for c in r.as_array().ok_or("w1 row")? {
            w1.push(c.as_f64().unwrap_or(0.0) as f32);
        }
    }
    let b1: Vec<f32> = layers[0].get("b").and_then(|x| x.as_array()).ok_or("b1")?.iter().map(|x| x.as_f64().unwrap_or(0.0) as f32).collect();
    let w2_rows = layers[1].get("w").and_then(|x| x.as_array()).ok_or("w2")?;
    let mut w2 = Vec::with_capacity(3 * 8);
    for r in w2_rows {
        for c in r.as_array().ok_or("w2 row")? {
            w2.push(c.as_f64().unwrap_or(0.0) as f32);
        }
    }
    let b2: Vec<f32> = layers[1].get("b").and_then(|x| x.as_array()).ok_or("b2")?.iter().map(|x| x.as_f64().unwrap_or(0.0) as f32).collect();

    let mut x = [0.0f32; 22];
    for (i, tok) in input.split_whitespace().take(22).enumerate() {
        let v: f32 = tok.parse().unwrap_or(0.0);
        let fv = if v.is_finite() { v } else { 0.0 };
        let s = if scale[i].abs() > 1e-12 { scale[i] } else { 1.0 };
        x[i] = (fv - mean[i]) / s;
    }

    let mut mem1 = [0.0f32; 8];
    let mut spk_sum = [0.0f32; 3];
    for _ in 0..t_steps {
        let mut spk1 = [0.0f32; 8];
        for h in 0..8 {
            let mut cur = b1[h];
            for i in 0..22 {
                cur += w1[h * 22 + i] * x[i];
            }
            mem1[h] = beta * mem1[h] + cur;
            if mem1[h] >= 1.0 {
                mem1[h] -= 1.0;
                spk1[h] = 1.0;
            }
        }
        for c in 0..3 {
            let mut out = b2[c];
            for h in 0..8 {
                out += w2[c * 8 + h] * spk1[h];
            }
            spk_sum[c] += out;
        }
    }
    let mut logits = [0.0f32; 3];
    let inv_t = 1.0 / (t_steps.max(1) as f32);
    for c in 0..3 {
        logits[c] = spk_sum[c] * inv_t;
    }
    let mut best = 0;
    if logits[1] > logits[best] { best = 1; }
    if logits[2] > logits[best] { best = 2; }
    Ok((best, logits))
}

fn find_weights_path(filename: &str) -> std::path::PathBuf {
    [
        Path::new("models/PS_rust").join(filename),
        Path::new("fpga/deploy_kv260/models/PS_rust").join(filename),
    ]
    .into_iter()
    .chain(
        env::current_exe()
            .ok()
            .and_then(|p| p.parent().and_then(|p| p.parent()).and_then(|p| p.parent()).and_then(|p| p.parent()).map(|p| p.join("models/PS_rust").join(filename))),
    )
    .find(|p| p.exists())
    .unwrap_or_else(|| Path::new("fpga/deploy_kv260/models/PS_rust").join(filename))
}

fn parse_f64_input(input: &str, expected: usize) -> Result<Vec<f64>, String> {
    let vals: Vec<f64> = input
        .split_whitespace()
        .map(|s| s.parse::<f64>().map_err(|e| format!("bad float '{}': {}", s, e)))
        .collect::<Result<Vec<_>, _>>()?;
    if vals.len() != expected {
        return Err(format!("Expected {} features, got {}", expected, vals.len()));
    }
    Ok(vals)
}

enum JVal {
    Num(f64),
    Arr(Vec<JVal>),
    Obj(Vec<(String, JVal)>),
    Null,
}

impl JVal {
    fn get(&self, key: &str) -> Option<&JVal> {
        match self {
            JVal::Obj(m) => m.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
    fn as_f64(&self) -> Option<f64> {
        match self { JVal::Num(n) => Some(*n), _ => None }
    }
    fn as_i64(&self) -> Option<i64> {
        self.as_f64().map(|n| n as i64)
    }
    fn as_u64(&self) -> Option<u64> {
        self.as_f64().map(|n| n as u64)
    }
    fn as_array(&self) -> Option<&Vec<JVal>> {
        match self { JVal::Arr(a) => Some(a), _ => None }
    }
}

fn skip_ws(b: &[u8], i: &mut usize) {
    while *i < b.len() && b[*i].is_ascii_whitespace() {
        *i += 1;
    }
}

fn parse_jstr(b: &[u8], i: &mut usize) -> Result<String, String> {
    *i += 1; // skip '"'
    let start = *i;
    while *i < b.len() && b[*i] != b'"' {
        if b[*i] == b'\\' { *i += 1; }
        *i += 1;
    }
    let s = std::str::from_utf8(&b[start..*i]).map_err(|e| e.to_string())?.to_string();
    if *i < b.len() { *i += 1; }
    Ok(s)
}

fn parse_jval(b: &[u8], i: &mut usize) -> Result<JVal, String> {
    skip_ws(b, i);
    if *i >= b.len() { return Err("eof".into()); }
    match b[*i] {
        b'{' => {
            *i += 1;
            let mut m = Vec::new();
            loop {
                skip_ws(b, i);
                if *i < b.len() && b[*i] == b'}' { *i += 1; break; }
                let k = parse_jstr(b, i)?;
                skip_ws(b, i);
                if *i < b.len() && b[*i] == b':' { *i += 1; }
                let v = parse_jval(b, i)?;
                m.push((k, v));
                skip_ws(b, i);
                if *i < b.len() && b[*i] == b',' { *i += 1; }
            }
            Ok(JVal::Obj(m))
        }
        b'[' => {
            *i += 1;
            let mut a = Vec::new();
            loop {
                skip_ws(b, i);
                if *i < b.len() && b[*i] == b']' { *i += 1; break; }
                a.push(parse_jval(b, i)?);
                skip_ws(b, i);
                if *i < b.len() && b[*i] == b',' { *i += 1; }
            }
            Ok(JVal::Arr(a))
        }
        b'"' => {
            let _ = parse_jstr(b, i)?;
            Ok(JVal::Null)
        }
        b'n' => { *i += 4; Ok(JVal::Null) }
        _ => {
            let start = *i;
            while *i < b.len() && (b[*i].is_ascii_digit() || matches!(b[*i], b'-' | b'+' | b'.' | b'e' | b'E')) {
                *i += 1;
            }
            let s = std::str::from_utf8(&b[start..*i]).map_err(|e| e.to_string())?;
            let n = s.parse::<f64>().map_err(|e| format!("num '{}': {}", s, e))?;
            Ok(JVal::Num(n))
        }
    }
}

fn infer_rf_ps(weights_path: &Path, input: &str) -> Result<(usize, [f64; 3]), String> {
    let txt = std::fs::read_to_string(weights_path).map_err(|e| format!("read weights: {}", e))?;
    let mut idx = 0;
    let v = parse_jval(txt.as_bytes(), &mut idx)?;
    let n_features = v.get("n_features").and_then(|x| x.as_u64()).ok_or("missing n_features")? as usize;
    let x = parse_f64_input(input, n_features)?;
    let trees = v.get("trees").and_then(|x| x.as_array()).ok_or("missing trees")?;
    let mut probs = [0.0f64; 3];
    for tree in trees {
        let cl = tree.get("children_left").and_then(|x| x.as_array()).ok_or("children_left")?;
        let cr = tree.get("children_right").and_then(|x| x.as_array()).ok_or("children_right")?;
        let feat = tree.get("feature").and_then(|x| x.as_array()).ok_or("feature")?;
        let thresh = tree.get("threshold").and_then(|x| x.as_array()).ok_or("threshold")?;
        let val = tree.get("value").and_then(|x| x.as_array()).ok_or("value")?;
        let mut node = 0usize;
        loop {
            let left = cl[node].as_i64().unwrap_or(-1);
            if left == -1 {
                let leaf = val[node].as_array().ok_or("leaf")?;
                let sum: f64 = leaf.iter().filter_map(|c| c.as_f64()).sum();
                if sum > 0.0 {
                    for c in 0..3 {
                        probs[c] += leaf[c].as_f64().unwrap_or(0.0) / sum;
                    }
                }
                break;
            }
            let f_idx = feat[node].as_u64().unwrap_or(0) as usize;
            let t = thresh[node].as_f64().unwrap_or(0.0);
            node = if x[f_idx] <= t {
                left as usize
            } else {
                cr[node].as_i64().unwrap_or(-1) as usize
            };
        }
    }
    let n_trees = trees.len() as f64;
    if n_trees > 0.0 {
        for p in &mut probs {
            *p /= n_trees;
        }
    }
    let mut best = 0;
    if probs[1] > probs[best] { best = 1; }
    if probs[2] > probs[best] { best = 2; }
    Ok((best, probs))
}

fn infer_svm_ps(weights_path: &Path, input: &str) -> Result<(usize, [f64; 3]), String> {
    let txt = std::fs::read_to_string(weights_path).map_err(|e| format!("read weights: {}", e))?;
    let mut idx = 0;
    let v = parse_jval(txt.as_bytes(), &mut idx)?;
    let mean: Vec<f64> = v.get("mean").and_then(|x| x.as_array()).ok_or("mean")?.iter().map(|x| x.as_f64().unwrap_or(0.0)).collect();
    let scale: Vec<f64> = v.get("scale").and_then(|x| x.as_array()).ok_or("scale")?.iter().map(|x| x.as_f64().unwrap_or(1.0)).collect();
    let gamma = v.get("gamma").and_then(|x| x.as_f64()).ok_or("gamma")?;
    let n_support: Vec<usize> = v.get("n_support").and_then(|x| x.as_array()).ok_or("n_support")?.iter().map(|x| x.as_u64().unwrap_or(0) as usize).collect();
    let svs = v.get("support_vectors").and_then(|x| x.as_array()).ok_or("support_vectors")?;
    let dual_coef = v.get("dual_coef").and_then(|x| x.as_array()).ok_or("dual_coef")?;
    let intercept: Vec<f64> = v.get("intercept").and_then(|x| x.as_array()).ok_or("intercept")?.iter().map(|x| x.as_f64().unwrap_or(0.0)).collect();

    let raw_x = parse_f64_input(input, mean.len())?;
    let x: Vec<f64> = raw_x.iter().enumerate().map(|(i, &val)| (val - mean[i]) / scale[i]).collect();

    let mut kernels = Vec::with_capacity(svs.len());
    for sv in svs {
        let sv_arr = sv.as_array().ok_or("sv row")?;
        let mut sq = 0.0f64;
        for (d, val) in sv_arr.iter().enumerate() {
            let diff = x[d] - val.as_f64().unwrap_or(0.0);
            sq += diff * diff;
        }
        kernels.push((-gamma * sq).exp());
    }

    let n_cls = n_support.len();
    let mut start = vec![0usize; n_cls];
    for i in 1..n_cls {
        start[i] = start[i - 1] + n_support[i - 1];
    }

    let mut dec = [0.0f64; 3];
    let mut votes = [0usize; 3];
    let mut p = 0usize;
    for i in 0..n_cls {
        for j in (i + 1)..n_cls {
            let mut sum = intercept[p];
            let dc_i = dual_coef[j - 1].as_array().ok_or("dc_i")?;
            let dc_j = dual_coef[i].as_array().ok_or("dc_j")?;
            for k in start[i]..(start[i] + n_support[i]) {
                sum += dc_i[k].as_f64().unwrap_or(0.0) * kernels[k];
            }
            for k in start[j]..(start[j] + n_support[j]) {
                sum += dc_j[k].as_f64().unwrap_or(0.0) * kernels[k];
            }
            dec[p] = sum;
            if sum > 0.0 {
                votes[i] += 1;
            } else {
                votes[j] += 1;
            }
            p += 1;
        }
    }

    let mut best = 0;
    if votes[1] > votes[best] { best = 1; }
    if votes[2] > votes[best] { best = 2; }
    Ok((best, dec))
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: rust_infer <SNN|RF|SVM|SNN_PS> < floats_whitespace_separated");
        std::process::exit(1);
    }
    let model = args[1].to_uppercase();
    if model == "SNN_PS" || model == "RF_PS" || model == "SVM_PS" {
        let mut input = String::new();
        if let Err(e) = io::stdin().read_to_string(&mut input) {
            eprintln!("Failed to read stdin: {}", e);
            std::process::exit(1);
        }
        let res = match model.as_str() {
            "SNN_PS" => infer_snn_ps(&find_weights_path("snn_ps_weights.json"), &input)
                .map(|(c, l)| (c, [l[0] as f64, l[1] as f64, l[2] as f64])),
            "RF_PS" => infer_rf_ps(&find_weights_path("rf_ps_weights.json"), &input),
            "SVM_PS" => infer_svm_ps(&find_weights_path("svm_ps_weights.json"), &input),
            _ => unreachable!(),
        };
        match res {
            Ok((cls, scores)) => {
                println!("{} {:.6} {:.6} {:.6}", cls, scores[0], scores[1], scores[2]);
                return;
            }
            Err(e) => {
                eprintln!("{}", e);
                std::process::exit(1);
            }
        }
    }
    let base_addr = match pl_addr(&model) {
        Some(a) => a,
        None => {
            eprintln!("Unsupported PL model: {}", model);
            std::process::exit(1);
        }
    };

    if !Path::new("/sys/firmware/devicetree/base/axi/fault_snn_top@A0000000").exists() {
        eprintln!("Overlay dga_kv260 belum aktif di PL.");
        std::process::exit(2);
    }

    let mut input = String::new();
    if let Err(e) = io::stdin().read_to_string(&mut input) {
        eprintln!("Failed to read stdin: {}", e);
        std::process::exit(1);
    }

    let mut vec28 = [0.0f32; 28];
    for (i, tok) in input.split_whitespace().take(28).enumerate() {
        let v: f32 = tok.parse().unwrap_or(0.0);
        vec28[i] = if v.is_finite() { v } else { 0.0 };
    }

    let file = match OpenOptions::new().read(true).write(true).open("/dev/mem") {
        Ok(f) => f,
        Err(e) => {
            eprintln!("PermissionError /dev/mem: {}", e);
            std::process::exit(3);
        }
    };

    unsafe {
        let mem = mmap(
            ptr::null_mut(),
            0x1000,
            PROT_READ | PROT_WRITE,
            MAP_SHARED,
            file.as_raw_fd(),
            base_addr,
        );
        if mem == MAP_FAILED {
            eprintln!("mmap failed for 0x{:08X}", base_addr);
            std::process::exit(1);
        }

        for (i, &val) in vec28.iter().enumerate() {
            let off = 0x80 + i * 4;
            ptr::write_volatile(mem.add(off) as *mut u32, val.to_bits());
        }

        // ap_start = 1
        ptr::write_volatile(mem as *mut u32, 0x01);

        let deadline = Instant::now() + Duration::from_secs(2);
        let mut ctrl: u32;
        loop {
            ctrl = ptr::read_volatile(mem as *const u32);
            if (ctrl & 0x06) != 0 {
                break;
            }
            if Instant::now() >= deadline {
                munmap(mem, 0x1000);
                eprintln!("PL IP {} @ 0x{:08X} timeout (AP_CTRL=0x{:08X})", model, base_addr, ctrl);
                std::process::exit(4);
            }
            thread::sleep(Duration::from_micros(100));
        }

        let cls_idx = ptr::read_volatile(mem.add(0x20) as *const i32);
        let r0 = f32::from_bits(ptr::read_volatile(mem.add(0x10) as *const u32));
        let r1 = f32::from_bits(ptr::read_volatile(mem.add(0x14) as *const u32));
        let r2 = f32::from_bits(ptr::read_volatile(mem.add(0x18) as *const u32));

        munmap(mem, 0x1000);
        println!("{} {} {} {}", cls_idx, r0, r1, r2);
    }
}
