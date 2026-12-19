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

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: rust_infer <SNN|RF|SVM> < 28_floats_whitespace_separated");
        std::process::exit(1);
    }
    let model = args[1].to_uppercase();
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
