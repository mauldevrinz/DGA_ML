#![no_std]
#![no_main]

use teensy4_bsp as bsp;
use teensy4_panic as _;

use bsp::board;
use bsp::hal::flexpwm;
use bsp::interrupt;
use bsp::hal::timer::Blocking;
use bsp::hal::usbd::{BusAdapter, EndpointMemory, EndpointState, Speed};
use core::cell::RefCell;
use core::fmt::Write as _;
use cortex_m::interrupt::Mutex;
use embedded_hal::blocking::i2c::Write as _;
use embedded_hal::digital::v2::OutputPin;
use usb_device::bus::UsbBusAllocator;
use usb_device::device::{UsbDevice, UsbDeviceBuilder, UsbDeviceState, UsbVidPid};
use usb_device::UsbError;
use usbd_serial::{SerialPort, USB_CLASS_CDC};

use ads1x1x::{Ads1x1x, ChannelSelection, SlaveAddr, FullScaleRange, DynamicOneShot};

// ===================================================
// INA226 pada I2C1. Semua array memakai urutan [INA1, INA2].
// Kedua IC mengukur shunt dan bus secara kontinu, masing-masing 1,1 ms.
// INA1 (0x41, aktuator) merata-ratakan 128 pasang konversi, sekitar 281,6 ms.
// INA2 (0x40, sensor dan MCU) merata-ratakan 256 pasang, sekitar 563,2 ms.
// Ini periode pembaruan register. Interval pengiriman SAMPLE mengikuti loop akuisisi.
const INA226_CONFIG: [u16; 2] = [0x4927, 0x4B27];
const INA226_REG_CONFIG: u8 = 0x00;
const INA226_REG_BUS: u8 = 0x02;
const INA226_REG_CURRENT: u8 = 0x04;
const INA226_REG_CALIB: u8 = 0x05;
const INA226_REG_MASK_ENABLE: u8 = 0x06;
const INA226_CAL_VALUE: u16 = 2048;
const INA226_READY: u16 = 1 << 3;
const INA226_OVERFLOW: u16 = 1 << 2;
// Parser SAMPLE memerlukan angka hingga. Jika data satu kanal tidak valid,
// tegangan, arus, dan daya kanal itu semuanya dikirim sebagai -1.
// Abaikan ketiga nilai tersebut saat menghitung statistik. Nol tetap sah.
const INA226_INVALID: f32 = -1.0;

// Kalibrasi kandidat berdasarkan perbandingan dengan Hantek.
// INA1: koefisien lama dibagi 1,0643 untuk mengoreksi bias rerata lima uji.
// INA2: offset lama ditambah 30,05 mA berdasarkan bagian awal uji 4410.
// Validasi kembali pada beban independen setelah pemrograman Teensy.
const INA226_CURRENT_LSB: f32 = 0.0005;
const INA226_CURRENT_GAIN: [f32; 2] = [0.70572, 1.0];
const INA226_CURRENT_OFFSET_A: [f32; 2] = [-0.01043, -0.25715];
const INA2_ALPHA: f32 = 0.2;

// Masukan berupa hitungan register bertanda. Keluaran dalam ampere.
// INA1 langsung mengikuti hasil averaging IC. EMA hanya berlaku pada INA2.
// Sampel valid pertama setelah reset menjadi nilai awal EMA.
fn ina_current_a(i: usize, raw: i16, ema: &mut Option<f32>) -> f32 {
    let amps = raw as f32 * INA226_CURRENT_LSB;
    let calibrated = (amps * INA226_CURRENT_GAIN[i] + INA226_CURRENT_OFFSET_A[i]).max(0.0);
    if i == 0 {
        return calibrated;
    }
    let filtered = match *ema {
        Some(previous) => previous + INA2_ALPHA * (calibrated - previous),
        None => calibrated,
    };
    *ema = Some(filtered);
    filtered
}

// Setiap transaksi tulis atau baca dicoba maksimal tiga kali.

// Jika seluruh percobaan gagal, kembalikan galat I2C terakhir.
fn ina226_write<I2C>(i2c: &mut I2C, addr: u8, reg: u8, value: u16)
    -> Result<(), I2C::Error>
where
    I2C: embedded_hal::blocking::i2c::Write,
{
    let [hi, lo] = value.to_be_bytes();
    let data = [reg, hi, lo];
    for _ in 0..2 {
        if i2c.write(addr, &data).is_ok() {
            return Ok(());
        }
    }
    i2c.write(addr, &data)
}

// Register INA226 mengirim byte paling signifikan terlebih dahulu.
fn ina226_read<I2C>(i2c: &mut I2C, addr: u8, reg: u8) -> Result<u16, I2C::Error>
where
    I2C: embedded_hal::blocking::i2c::WriteRead,
{
    let mut buf = [0u8; 2];
    for _ in 0..2 {
        if i2c.write_read(addr, &[reg], &mut buf).is_ok() {
            return Ok(u16::from_be_bytes(buf));
        }
    }
    i2c.write_read(addr, &[reg], &mut buf)?;
    Ok(u16::from_be_bytes(buf))
}

// Verifikasi CONFIG dan CAL untuk mendeteksi reset atau kegagalan komunikasi.
fn ina226_verified<I2C>(i2c: &mut I2C, addr: u8, config: u16) -> bool
where
    I2C: embedded_hal::blocking::i2c::WriteRead,
{
    ina226_read(i2c, addr, INA226_REG_CONFIG).ok() == Some(config)
        && ina226_read(i2c, addr, INA226_REG_CALIB).ok() == Some(INA226_CAL_VALUE)
}

fn ina226_init<I2C>(i2c: &mut I2C, addr: u8, config: u16) -> bool
where
    I2C: embedded_hal::blocking::i2c::Write + embedded_hal::blocking::i2c::WriteRead,
{
    // Tulis CAL sebelum CONFIG agar konversi baru memakai kalibrasi yang benar.
    ina226_write(i2c, addr, INA226_REG_CALIB, INA226_CAL_VALUE).is_ok()
        && ina226_write(i2c, addr, INA226_REG_CONFIG, config).is_ok()
        && ina226_verified(i2c, addr, config)
}

fn ina226_sample<I2C>(i2c: &mut I2C, addr: u8, config: u16) -> Option<(u16, i16)>
where
    I2C: embedded_hal::blocking::i2c::Write + embedded_hal::blocking::i2c::WriteRead,
{
    // Jika verifikasi gagal, atur ulang hanya kanal yang bermasalah.
    if !ina226_verified(i2c, addr, config) {
        if !ina226_init(i2c, addr, config) {
            return None;
        }
        // Setelah inisialisasi ulang, tunggu siklus berikutnya untuk membaca hasil baru.
        return None;
    }
    // Membaca Mask/Enable menghapus flag CVRF (bit 3).
    // Lewati sampel jika konversi belum selesai atau terjadi overflow (bit 2).
    let status = ina226_read(i2c, addr, INA226_REG_MASK_ENABLE).ok()?;
    if status & INA226_READY == 0 || status & INA226_OVERFLOW != 0 {
        return None;
    }
    let bus = ina226_read(i2c, addr, INA226_REG_BUS).ok()?;
    let current = ina226_read(i2c, addr, INA226_REG_CURRENT).ok()? as i16;
    Some((bus, current))
}

// ===================================================
// Peltier / BTS7960 - konversi duty cycle (0..=1000 permil) menjadi nilai
// compare "turn off" untuk FlexPWM. Counter submodule dijalankan penuh dari
// i16::MIN sampai i16::MAX (lihat init di main), dan pulsa PWM aktif mulai
// dari i16::MIN (turn_on tetap) sampai nilai balikan fungsi ini (turn_off).
// ===================================================
fn pwm_permille_to_turn_off(permille: u16) -> i16 {
    let permille = permille.min(1000) as i32;
    let span = u16::MAX as i32 + 1; // 65536, lebar penuh counter i16
    let value = i16::MIN as i32 + (span * permille) / 1000;
    value.clamp(i16::MIN as i32, i16::MAX as i32) as i16
}

// ===================================================
// Peltier: PWM, batas daya, dan ramp. Semua pengaturan Peltier ada di sini.
//   - Frekuensi PWM = 150 MHz / PELTIER_PWM_PERIOD. 10000 = 15 kHz (di atas batas
//     dengar, di bawah batas BTS7960 ~25 kHz); 65536 = ~2.3 kHz (seperti program
//     asli). CATATAN: tanpa filter LC di output, frekuensi TIDAK mengurangi ripple
//     arus Peltier (2.3 kHz dan 15 kHz sama saja); frekuensi hanya mengubah bunyi
//     dan rugi switching. Di duty 100% tidak ada PWM sehingga tidak ada ripple.
//     Pompa tetap memakai pwm_permille_to_turn_off (~2.3 kHz), tidak diubah.
//   - PELTIER_MAX_PCT dipakai DI DALAM FuzzyPid::compute (supaya anti-windup
//     tahu batasnya) DAN di set_peltier_power (pagar terakhir untuk PWR= manual
//     dan SAFETY_COOL/HEAT). Sekarang 100% (tanpa batas, seperti program asli)
//     supaya suhu minimum maksimal. Untuk umur modul lebih panjang, turunkan ke
//     80-90% dan ukur arus INA226 aktuator (0x41): jaga <= ~8 A (70-80% Imax 10 A).
//     Hanya untuk suplai Peltier 12 V. Kalau suplai 24 V, JANGAN pakai 100%.
//   - PELTIER_RAMP_STEP: kenaikan |power| maksimum per pemanggilan
//     set_peltier_power; penurunan dan mati langsung; balik arah lewat 0 dulu.
// ===================================================
const PELTIER_PWM_PERIOD: i32 = 10000;
const PELTIER_PWM_RELOAD: i16 = (i16::MIN as i32 + PELTIER_PWM_PERIOD - 1) as i16;
const PELTIER_MAX_PCT: i16 = 100;
const PELTIER_RAMP_STEP: i16 = 5;

// Koreksi suhu chamber SHT30 (0x44) untuk kontrol PID dan keluaran SAMPLE.
// Proteksi batas suhu tetap memakai pembacaan sebelum koreksi.
const CHAMBER_TEMP_OFFSET_C: f32 = 1.0;

// Batas suhu safety (pembacaan SHT30/SHT31 yang valid):
//   suhu >= SAFETY_TEMP_MAX_C -> SAFETY_COOL (paksa mendinginkan, dibatasi PELTIER_MAX_PCT)
//   suhu <= SAFETY_TEMP_MIN_C -> SAFETY_HEAT (paksa memanaskan, dibatasi PELTIER_MAX_PCT)
const SAFETY_TEMP_MAX_C: f32 = 55.0;
const SAFETY_TEMP_MIN_C: f32 = 0.0;

fn peltier_permille_to_turn_off(permille: u16) -> i16 {
    let permille = permille.min(1000) as i32;
    let value = i16::MIN as i32 + (PELTIER_PWM_PERIOD * permille) / 1000;
    value.clamp(i16::MIN as i32, i16::MAX as i32) as i16
}

// ===================================================
// USB CDC serial dua-arah. Menggantikan bsp::LoggingFrontend (yang cuma
// satu arah, Teensy -> PC) supaya firmware bisa menerima perintah dari
// host, misalnya "SETPOINT=25.5" untuk mengubah target suhu Peltier.
// ===================================================

    #[derive(Clone, Copy)]
    pub enum HostCmd {
        Setpoint(f32),
        Phase(&'static str),
        Cycle(u16),
        Pump1Pwm(u16),
        Pwr(i16),
        Heartbeat,
        ArmSystem,
    }

struct UsbComm<'a> {
    device: UsbDevice<'a, BusAdapter>,
    serial: SerialPort<'a, BusAdapter>,
    configured: bool,
    pending_cmds: [Option<HostCmd>; 8],
    pending_head: usize,
    pending_len: usize,
    tx_line_needs_resync: bool,
}

impl<'a> UsbComm<'a> {
    /// Jalankan mesin state USB. Harus dipanggil berkala (setiap ada
    /// tulis/baca, dan idealnya juga tiap iterasi loop) supaya host tetap
    /// menganggap device hidup dan transfer data benar-benar jalan.
    fn poll(&mut self) {
        if self.device.poll(&mut [&mut self.serial])
            && !self.configured
            && self.device.state() == UsbDeviceState::Configured
        {
            // Wajib dipanggil sekali setelah device pertama kali Configured,
            // sesuai requirement driver imxrt-usbd.
            self.device.bus().configure();
            self.configured = true;
        }
    }

    /// Write across USB packet boundaries with a finite wait for host polling.
    /// The short delay lets the next USB frame release a full endpoint without
    /// allowing a disconnected or stalled host to block the sensor loop forever.
    fn write_bytes_bounded(&mut self, mut bytes: &[u8]) -> bool {
        // CDC endpoint payload is 64 bytes. Give the host enough USB frames to
        // drain a complete telemetry line, while keeping a strict upper bound
        // on a stalled/disconnected host (about 200 ms at 1 ms per retry).
        let mut retries = 0u16;
        while !bytes.is_empty() {
            match self.serial.write(bytes) {
                Ok(0) | Err(UsbError::WouldBlock) => {
                    if retries >= 200 {
                        return false;
                    }
                    self.poll();
                    cortex_m::asm::delay(60000);
                    retries += 1;
                }
                Ok(n) => {
                    bytes = &bytes[n..];
                    retries = 0;
                }
                Err(_) => return false,
            }
        }
        true
    }

    /// Retry terbatas menjaga loop sensor tetap berjalan saat host berhenti membaca.
    fn write_line(&mut self, line: &str) {
        self.poll();
        if self.device.state() != UsbDeviceState::Configured {
            self.tx_line_needs_resync = false;
            return;
        }
        if self.tx_line_needs_resync {
            if !self.write_bytes_bounded(b"\r\n") { return; }
            self.tx_line_needs_resync = false;
        }
        if !self.write_bytes_bounded(line.as_bytes()) {
            self.tx_line_needs_resync = true;
            return;
        }
        if !self.write_bytes_bounded(b"\r\n") {
            self.tx_line_needs_resync = true;
        }
    }

    /// Baca perintah dari host secara non-blocking. Perintah yang datang
    /// bersamaan disimpan FIFO agar transisi CYCLE/PHASE/PWM tidak terlewat.
    fn poll_cmd(&mut self, rx_buf: &mut [u8], rx_len: &mut usize) -> Option<HostCmd> {
        if self.pending_len > 0 {
            let cmd = self.pending_cmds[self.pending_head].take();
            self.pending_head = (self.pending_head + 1) % self.pending_cmds.len();
            self.pending_len -= 1;
            return cmd;
        }

        self.poll();
        let mut chunk = [0u8; 64];
        let n = self.serial.read(&mut chunk).unwrap_or(0);
        if n == 0 {
            return None;
        }
        for &b in &chunk[..n] {
            if b == b'\n' || b == b'\r' {
                if *rx_len > 0 {
                    if let Ok(line) = core::str::from_utf8(&rx_buf[..*rx_len]) {
                        let line = line.trim();
                        let parsed = if let Some(rest) = line.strip_prefix("SETPOINT=") {
                            rest.trim().parse::<f32>().ok().map(HostCmd::Setpoint)
                        } else if let Some(rest) = line.strip_prefix("PHASE=") {
                            match rest.trim() {
                                "IDLE" => Some(HostCmd::Phase("IDLE")),
                                "INJECT" => Some(HostCmd::Phase("INJECT")),
                                "PURGE" => Some(HostCmd::Phase("PURGE")),
                                "OFF" => Some(HostCmd::Phase("OFF")),
                                _ => None,
                            }
                        } else if let Some(rest) = line.strip_prefix("CYCLE=") {
                            rest.trim().parse::<u16>().ok().map(HostCmd::Cycle)
                        } else if let Some(rest) = line.strip_prefix("PWM=") {
                            rest.trim().parse::<u16>().ok().map(HostCmd::Pump1Pwm)
                        } else if let Some(rest) = line.strip_prefix("PWR=") {
                            rest.trim().parse::<i16>().ok().map(HostCmd::Pwr)
                        } else if line == "HEARTBEAT" {
                            Some(HostCmd::Heartbeat)
                        } else if line == "SYSTEM_ARM" {
                            Some(HostCmd::ArmSystem)
                        } else {
                            None
                        };
                        if let Some(cmd) = parsed {
                            if self.pending_len < self.pending_cmds.len() {
                                let tail = (self.pending_head + self.pending_len) % self.pending_cmds.len();
                                self.pending_cmds[tail] = Some(cmd);
                                self.pending_len += 1;
                            }
                        }
                    }
                }
                *rx_len = 0;
            } else if *rx_len < rx_buf.len() {
                rx_buf[*rx_len] = b;
                *rx_len += 1;
            }
        }
        if self.pending_len > 0 {
            let cmd = self.pending_cmds[self.pending_head].take();
            self.pending_head = (self.pending_head + 1) % self.pending_cmds.len();
            self.pending_len -= 1;
            cmd
        } else {
            None
        }
    }
}

// ===================================================
// USB diservis dari interrupt (USB_OTG1), bukan cuma polling manual dari
// application code. Ini pola yang sama dipakai bsp::LoggingFrontend (yang
// dulu dipakai di sini dan terbukti stabil) - polling manual dari main()
// saja ternyata tidak cukup responsif terhadap SETUP packet pertama dari
// host, menyebabkan Windows gagal membaca device descriptor sepenuhnya
// ("Invalid Device Descriptor" / VID:PID kosong di Device Manager/usbipd).
// ===================================================
static USB_COMM: Mutex<RefCell<Option<UsbComm<'static>>>> = Mutex::new(RefCell::new(None));

fn with_usb_comm<R>(f: impl FnOnce(&mut UsbComm<'static>) -> R) -> Option<R> {
    cortex_m::interrupt::free(|cs| USB_COMM.borrow(cs).borrow_mut().as_mut().map(f))
}

macro_rules! process_usb_commands {
    ($rx_buf:expr, $rx_len:expr, $setpoint:expr, $phase:expr, $cycle:expr, $pump1_pwm:expr, $pwr_mode:expr, $pwr_val:expr, $heartbeat_missed:expr, $watchdog_tripped:expr, $set_pump_fn:expr, $p41:expr, $p39:expr, $p40:expr, $p14:expr, $p38:expr) => {
        while let Some(cmd) = with_usb_comm(|comm| comm.poll_cmd($rx_buf, $rx_len)).flatten() {
            match cmd {
                HostCmd::Setpoint(val) => {
                    $setpoint = val;
                    $pwr_mode = false;
                    usb_println!("ACK SETPOINT = {:.2} C", $setpoint);
                },
                HostCmd::Phase(p) => {
                    if p != "OFF" && $watchdog_tripped {
                        usb_println!("NACK PHASE = WATCHDOG_LATCHED");
                    } else {
                        $phase = p;
                        usb_println!("ACK PHASE = {}", p);

                        // Handle Phases immediately
                        match $phase {
                        "IDLE" => {
                            let _ = $p41.set_high(); // Pump 3 ON
                            let _ = $p39.set_high(); // SV2
                            let _ = $p40.set_high(); // SV3
                            let _ = $p14.set_high(); // Pump 2 ON
                            let _ = $p38.set_low(); // SV1
                            $set_pump_fn(0);
                        },
                        "INJECT" => {
                            $set_pump_fn($pump1_pwm); // Pump 1
                            let _ = $p38.set_high(); // SV1
                            let _ = $p14.set_low(); // Pump 2
                            let _ = $p41.set_low(); // Pump 3
                            let _ = $p40.set_low(); // SV3
                            let _ = $p39.set_low(); // SV2
                        },
                        "PURGE" => {
                            let _ = $p41.set_high(); // Pump 3 ON
                            let _ = $p39.set_high(); // SV2
                            let _ = $p40.set_high(); // SV3
                            let _ = $p38.set_low(); // SV1
                            let _ = $p14.set_high(); // Pump 2 ON
                            $set_pump_fn(0);
                        },
                        _ => { // OFF
                            let _ = $p14.set_low();
                            let _ = $p38.set_low();
                            let _ = $p39.set_low();
                            let _ = $p40.set_low();
                            let _ = $p41.set_low();
                            $set_pump_fn(0);
                        }
                        }
                    }
                },
                HostCmd::Cycle(value) => {
                    $cycle = value;
                    usb_println!("ACK CYCLE = {}", value);
                },
                HostCmd::Pump1Pwm(val) => {
                    let val_permille = (val.min(100) as u16) * 10;
                    $pump1_pwm = val_permille;
                    usb_println!("ACK PWM = {}%", val.min(100));
                    if $phase == "INJECT" {
                        $set_pump_fn($pump1_pwm);
                    }
                },
                HostCmd::Pwr(val) => {
                    $pwr_mode = true;
                    $pwr_val = val;
                    usb_println!("ACK PWR = {}", val);
                },
                HostCmd::Heartbeat => { $heartbeat_missed = 5000; },
                HostCmd::ArmSystem => {
                    $phase = "OFF";
                    let _ = $p14.set_low();
                    let _ = $p38.set_low();
                    let _ = $p39.set_low();
                    let _ = $p40.set_low();
                    let _ = $p41.set_low();
                    $set_pump_fn(0);
                    $watchdog_tripped = false;
                    $heartbeat_missed = 5000;
                    usb_println!("ACK SYSTEM_ARMED");
                }
            }
        }
    }
}

#[bsp::rt::interrupt]
fn USB_OTG1() {
    with_usb_comm(|comm| comm.poll());
}

/// Buffer baris tetap (tanpa alokasi heap, cocok untuk no_std) dipakai
/// untuk memformat teks sebelum dikirim lewat `UsbComm::write_line`.
struct LineBuf {
    buf: [u8; 512],
    len: usize,
}

impl LineBuf {
    fn new() -> Self {
        Self { buf: [0; 512], len: 0 }
    }

    fn as_str(&self) -> &str {
        core::str::from_utf8(&self.buf[..self.len]).unwrap_or("")
    }
}

impl core::fmt::Write for LineBuf {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        let bytes = s.as_bytes();
        let remaining = self.buf.len() - self.len;
        let n = bytes.len().min(remaining);
        self.buf[self.len..self.len + n].copy_from_slice(&bytes[..n]);
        self.len += n;
        Ok(())
    }
}

/// Pengganti `log::info!` lama: format ke `LineBuf` lalu kirim lewat
/// `UsbComm`. Dipakai persis seperti `log::info!(...)` sebelumnya.
macro_rules! usb_println {
    ($($arg:tt)*) => {{
        let mut line = LineBuf::new();
        let _ = write!(line, $($arg)*);
        with_usb_comm(|comm| comm.write_line(line.as_str()));
    }};
}

// ===================================================
// NDIR SENSOR — SGX IR12EM inline processing
// Ported from HydroCarbon-ELKA/hello-world (RTIC) → polling loop.
// Signal chain: ADS1115 raw → Median5 → EMA → NdirState → ProcessedFilter
// ===================================================

// -- Tuning constants (adjusted for ADS1115 16-bit, 0..32767 single-ended) --
const NDIR_RAW_EMA_ALPHA:  f32 = 0.25;    // EMA weight for raw ADC channels
const NDIR_PROC_EMA_ALPHA: f32 = 0.20;    // EMA weight for ratio/response/absorbance
const NDIR_HALF_PERIOD_MS: u32 = 125;     // 4 Hz lamp, 50% duty → 125 ms half-period
const NDIR_BASELINE_CYCLES: u32 = 80;     // pairs for baseline (~80 s at 1 pair/s loop)

const MOX_EMA_ALPHA:       f32 = 0.20;    // EMA weight for slow MOX sensors

/// Single-channel EMA: y[n] = α·x[n] + (1-α)·y[n-1]
#[derive(Clone, Copy)]
struct NdirEma { alpha: f32, value: f32, initialized: bool }

impl NdirEma {
    const fn new(alpha: f32) -> Self {
        Self { alpha, value: 0.0, initialized: false }
    }
    fn update(&mut self, x: f32) -> f32 {
        if !self.initialized {
            self.value = x;
            self.initialized = true;
        } else {
            self.value = self.alpha * x + (1.0 - self.alpha) * self.value;
        }
        self.value
    }
    fn update_i16(&mut self, x: i16) -> i16 {
        self.update(x as f32) as i16
    }
    fn as_u16(&self) -> u16 {
        self.value.max(0.0).min(u16::MAX as f32) as u16
    }
}

/// Median-of-5 sliding window denoiser.
struct NdirMedian5 { buf: [u16; 5], idx: usize, filled: u8 }

impl NdirMedian5 {
    const fn new() -> Self {
        Self { buf: [0; 5], idx: 0, filled: 0 }
    }
    fn update(&mut self, x: u16) -> u16 {
        self.buf[self.idx] = x;
        self.idx = (self.idx + 1) % 5;
        if self.filled < 5 { self.filled += 1; }
        let n = self.filled as usize;
        let mut s = [0u16; 5];
        s[..n].copy_from_slice(&self.buf[..n]);
        // Insertion sort on ≤5 elements — trivially fast.
        for i in 1..n {
            let key = s[i];
            let mut j = i;
            while j > 0 && s[j - 1] > key { s[j] = s[j - 1]; j -= 1; }
            s[j] = key;
        }
        s[n / 2]
    }
}

/// Combined per-channel filter: Median5 → EMA.
struct NdirChannelFilter { median: NdirMedian5, ema: NdirEma }

impl NdirChannelFilter {
    const fn new(alpha: f32) -> Self {
        Self { median: NdirMedian5::new(), ema: NdirEma::new(alpha) }
    }
    /// Push raw ADC count. Returns (median_u16, ema_f32).
    fn update(&mut self, raw: u16) -> (u16, f32) {
        let med = self.median.update(raw);
        let ema = self.ema.update(med as f32);
        (med, ema)
    }
    /// EMA output rounded to u16.
    fn filt_u16(&self) -> u16 { self.ema.as_u16() }
}

/// ON half-cycle raw sample.
#[derive(Clone, Copy, Default)]
struct NdirHalfSample { act: u16, reference: u16 }

/// Values produced after one complete ON/OFF lamp pair.
#[derive(Clone, Copy, Default)]
struct NdirProcessedSample {
    _act_diff:       i32,
    _ref_diff:       i32,
    ratio:          f32,
    baseline_ratio: f32,
    response_pct:   f32,
    baseline_ready: bool,
}

/// NDIR state machine — pure math, no HAL.
struct NdirState {
    on_sample:       Option<NdirHalfSample>,
    baseline_sum:    f32,
    baseline_count:  u32,
    baseline_target: u32,
    baseline_ratio:  f32,
    baseline_ready:  bool,
}

impl NdirState {
    const fn new(baseline_target: u32) -> Self {
        Self {
            on_sample: None, baseline_sum: 0.0, baseline_count: 0,
            baseline_target, baseline_ratio: 1.0, baseline_ready: false,
        }
    }

    /// Store ON-phase sample (filtered u16 values).
    fn capture_on(&mut self, act: u16, reference: u16) {
        self.on_sample = Some(NdirHalfSample { act, reference });
    }

    /// Store OFF-phase sample, compute and return the processed pair.
    /// Returns None if there is no ON sample or the reference delta is zero.
    fn capture_off_and_process(
        &mut self, act_off: u16, ref_off: u16,
    ) -> Option<NdirProcessedSample> {
        let on = self.on_sample.take()?;
        // Preserve direction: a negative delta means the OFF reading was
        // higher than the ON reading. Only a zero denominator is undefined.
        let act_diff = on.act as i32 - act_off as i32;
        let ref_diff = on.reference as i32 - ref_off as i32;
        if ref_diff == 0 { return None; }

        let ratio = act_diff as f32 / ref_diff as f32;

        if !self.baseline_ready {
            self.baseline_sum   += ratio;
            self.baseline_count += 1;
            if self.baseline_count >= self.baseline_target {
                self.baseline_ratio = self.baseline_sum / self.baseline_count as f32;
                self.baseline_ready = true;
            }
            return Some(NdirProcessedSample {
                _act_diff: act_diff, _ref_diff: ref_diff, ratio,
                baseline_ratio: self.baseline_ratio,
                response_pct: 0.0, baseline_ready: self.baseline_ready,
            });
        }

        let response_pct = if self.baseline_ratio.abs() > f32::EPSILON {
            ((ratio - self.baseline_ratio) / self.baseline_ratio) * 100.0
        } else {
            0.0
        };
        Some(NdirProcessedSample {
            _act_diff: act_diff, _ref_diff: ref_diff, ratio,
            baseline_ratio: self.baseline_ratio,
            response_pct, baseline_ready: true,
        })
    }
}

/// EMA filters for processed outputs (ratio, response_pct, absorbance).
struct NdirProcessedFilter {
    ratio_ema:      NdirEma,
    response_ema:   NdirEma,
    absorbance_ema: NdirEma,
}

/// Output of NdirProcessedFilter::update.
#[derive(Clone, Copy)]
struct NdirFilteredProcessed {
    ratio_filt:    f32,
    response_filt: f32,
    abs_raw:       f32,
    abs_filt:      f32,
}

impl NdirProcessedFilter {
    const fn new(alpha: f32) -> Self {
        Self {
            ratio_ema:      NdirEma::new(alpha),
            response_ema:   NdirEma::new(alpha),
            absorbance_ema: NdirEma::new(alpha),
        }
    }
    fn update(
        &mut self, ratio: f32, response_pct: f32, baseline_ratio: f32,
    ) -> NdirFilteredProcessed {
        let ratio_filt    = self.ratio_ema.update(ratio);
        let response_filt = self.response_ema.update(response_pct);
        let abs_raw       = ndir_absorbance(ratio, baseline_ratio);
        let abs_filt      = self.absorbance_ema.update(abs_raw);
        NdirFilteredProcessed { ratio_filt, response_filt, abs_raw, abs_filt }
    }
}

/// Beer-Lambert absorbance: A = −ln(ratio / baseline_ratio)
fn ndir_absorbance(ratio: f32, baseline_ratio: f32) -> f32 {
    if ratio == 0.0 || baseline_ratio == 0.0 { return 0.0; }
    let relative_ratio = ratio / baseline_ratio;
    // Beer-Lambert logarithm is real only for a positive ratio. This still
    // preserves negative absorbance when relative_ratio is greater than one.
    if relative_ratio <= 0.0 { return 0.0; }
    -ndir_ln_approx(relative_ratio)
}

/// Padé-1 ln approximation with range-reduction.
/// Accurate to ~1% for 0.5 < x < 2.0 (normal NDIR ratios).
fn ndir_ln_approx(x: f32) -> f32 {
    if x <= 0.0 { return 0.0; }
    let mut val = x;
    let mut adj = 0.0_f32;
    while val > 2.0 { val *= 0.5; adj += core::f32::consts::LN_2; }
    while val < 0.5 { val *= 2.0; adj -= core::f32::consts::LN_2; }
    let t = val - 1.0;
    2.0 * t / (val + 1.0) + adj
}

// ===================================================
// FUZZY PID CONTROLLER
// Mengikuti dokumentasi (Bagian 23, 24, 32.2 dan Lampiran B):
//   - gain dasar dari SIMC-PID pada model orde-2 (Tabel 13)
//   - 7x7 membership function segitiga, partition of unity
//   - inferensi Takagi-Sugeno orde-0, t-norm product, weighted average
//   - adaptasi gain multiplikatif: K = K0 * (1 + a * dK)
//   - derivatif pada pengukuran (tanpa derivative kick) + filter orde-1
//   - anti-windup: conditional integration
// Satuan internal: arus Peltier [A]. Dikonversi ke persen daya di akhir
// compute() dengan FPID_IMAX sebagai skala penuh (100 %).
// ===================================================
fn f32_min(a: f32, b: f32) -> f32 { if a < b { a } else { b } }
fn f32_max(a: f32, b: f32) -> f32 { if a > b { a } else { b } }
fn f32_clamp(v: f32, min: f32, max: f32) -> f32 { f32_min(f32_max(v, min), max) }

// Gain dasar (Tabel 13, baris SIMC-PID orde-2).
const FPID_KP0: f32 = 0.503;    // A/K
const FPID_KI0: f32 = 0.00206;  // A/(K s)
const FPID_KD0: f32 = 17.62;    // A s/K
// Skala penuh aktuator (Imax pada dokumentasi, placeholder 4 A).
const FPID_IMAX: f32 = 4.0;     // A  <=> +-100 % pada BTS7960
// Filter derivatif D(s) = Kd s / (1 + (Td/N) s)
const FPID_N: f32 = 8.0;
// Kedalaman adaptasi (a_p = a_i = a_d = 0,7).
const FPID_AP: f32 = 0.7;
const FPID_AI: f32 = 0.7;
const FPID_AD: f32 = 0.7;
// Normalisasi input fuzzy (Persamaan 63, nilai dry-run).
const FPID_KE: f32 = 2.5;       // K
const FPID_KDE: f32 = 0.08;     // K/s

// Pusat 7 segitiga: NB, NM, NS, ZO, PS, PM, PB (jarak sama, overlap 50 %).
const MF_CENT: [f32; 7] = [-1.0, -0.6666667, -0.3333333, 0.0, 0.3333333, 0.6666667, 1.0];

// Rule base (Tabel 15 / Lampiran B). Baris = e_N (NB..PB), kolom = de_N (NB..PB).
// Entri integer k berarti singleton k/3: NB=-3, NM=-2, NS=-1, ZO=0, PS=1, PM=2, PB=3.
const RULES_KP: [[i8; 7]; 7] = [
    [ 3,  3,  2,  2,  1,  0,  0],
    [ 3,  3,  2,  1,  1,  0, -1],
    [ 2,  2,  2,  1,  0, -1, -1],
    [ 2,  2,  1,  0, -1, -2, -2],
    [ 1,  1,  0, -1, -1, -2, -2],
    [ 1,  0, -1, -2, -2, -2, -3],
    [ 0,  0, -2, -2, -2, -3, -3],
];
const RULES_KI: [[i8; 7]; 7] = [
    [-3, -3, -2, -2, -1,  0,  0],
    [-3, -3, -2, -1, -1,  0,  0],
    [-3, -2, -1, -1,  0,  1,  1],
    [-2, -2, -1,  0,  1,  2,  2],
    [-2, -1,  0,  1,  1,  2,  3],
    [ 0,  0,  1,  1,  2,  3,  3],
    [ 0,  0,  1,  2,  2,  3,  3],
];
const RULES_KD: [[i8; 7]; 7] = [
    [ 1, -1, -3, -3, -3, -2,  1],
    [ 1, -1, -3, -2, -2, -1,  0],
    [ 0, -1, -2, -2, -1, -1,  0],
    [ 0, -1, -1, -1, -1, -1,  0],
    [ 0,  0,  0,  0,  0,  0,  0],
    [ 3,  1,  1,  1,  1,  1,  3],
    [ 3,  2,  2,  2,  1,  1,  3],
];

struct FuzzyPid {
    kp0: f32,
    ki0: f32,
    kd0: f32,
    // Gain yang sedang berlaku (hasil adaptasi sampel sebelumnya).
    kp: f32,
    ki: f32,
    kd: f32,
    integral: f32,       // = integral dari Ki*e*Ts, satuan A
    dfil: f32,           // turunan suhu terfilter dy/dt [K/s]
    y_prev: Option<f32>, // pengukuran sampel sebelumnya
}

impl FuzzyPid {
    fn new(kp0: f32, ki0: f32, kd0: f32) -> Self {
        Self {
            kp0, ki0, kd0,
            kp: kp0, ki: ki0, kd: kd0,
            integral: 0.0,
            dfil: 0.0,
            y_prev: None,
        }
    }

    /// Kosongkan state dinamis (integrator, filter derivatif, sampel lama).
    /// Dipanggil saat kontrol otomatis diaktifkan kembali setelah mode manual,
    /// supaya tidak ada integral basi atau lonjakan turunan.
    fn reset(&mut self) {
        self.kp = self.kp0;
        self.ki = self.ki0;
        self.kd = self.kd0;
        self.integral = 0.0;
        self.dfil = 0.0;
        self.y_prev = None;
    }

    fn trimf(x: f32, a: f32, b: f32, c: f32) -> f32 {
        if x <= a || x >= c {
            0.0
        } else if x <= b {
            (x - a) / (b - a)
        } else {
            (c - x) / (c - b)
        }
    }

    /// Derajat keanggotaan 7 segitiga untuk v dalam [-1, 1].
    fn memberships(v: f32) -> [f32; 7] {
        let v = f32_clamp(v, -1.0, 1.0);
        let mut mu = [0.0f32; 7];
        for i in 0..7 {
            let a = if i > 0 { MF_CENT[i - 1] } else { -2.0 };
            let b = MF_CENT[i];
            let c = if i < 6 { MF_CENT[i + 1] } else { 2.0 };
            mu[i] = Self::trimf(v, a, b, c);
        }
        mu
    }

    /// Takagi-Sugeno orde-0, t-norm product, weighted average (Persamaan 65).
    /// Mengembalikan (dKp, dKi, dKd) masing-masing dalam [-1, 1].
    fn infer(e_n: f32, de_n: f32) -> (f32, f32, f32) {
        let mu_e = Self::memberships(e_n);
        let mu_d = Self::memberships(de_n);
        let (mut skp, mut ski, mut skd, mut sw) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for i in 0..7 {
            for j in 0..7 {
                let w = mu_e[i] * mu_d[j];
                sw += w;
                skp += w * RULES_KP[i][j] as f32;
                ski += w * RULES_KI[i][j] as f32;
                skd += w * RULES_KD[i][j] as f32;
            }
        }
        if sw < 1e-9 {
            return (0.0, 0.0, 0.0);
        }
        (skp / (3.0 * sw), ski / (3.0 * sw), skd / (3.0 * sw))
    }

    /// Satu langkah kontrol. `y` = suhu terukur, `ts` = periode sampel [s].
    /// Mengembalikan daya Peltier dalam persen (-100..=100):
    /// positif = COOL, negatif = HEAT.
    fn compute(&mut self, setpoint: f32, y: f32, ts: f32) -> i16 {
        let ts = if ts > 0.0 { ts } else { 1.0 };

        // e = Tset - y (konvensi dokumentasi); plant bergain negatif,
        // maka hukum kontrol memakai inversi tanda eksplisit.
        let e = setpoint - y;

        // Derivatif pada pengukuran, terfilter: Tf = Kd / (N Kp).
        let dy = match self.y_prev {
            Some(p) => (y - p) / ts,
            None => 0.0,
        };
        let tf = f32_max(self.kd / f32_max(self.kp, 1e-9) / FPID_N, ts);
        self.dfil += (ts / tf) * (dy - self.dfil);
        self.y_prev = Some(y);

        // Lapisan fuzzy: laju error = -dy/dt.
        let e_n = f32_clamp(e / FPID_KE, -1.0, 1.0);
        let de_n = f32_clamp(-self.dfil / FPID_KDE, -1.0, 1.0);
        let (dkp, dki, dkd) = Self::infer(e_n, de_n);
        self.kp = f32_max(self.kp0 * (1.0 + FPID_AP * dkp), 0.0);
        self.ki = f32_max(self.ki0 * (1.0 + FPID_AI * dki), 0.0);
        self.kd = f32_max(self.kd0 * (1.0 + FPID_AD * dkd), 0.0);

        // u = -(Kp e + I - Kd dy/dt), disaturasi ke +-Imax.
        // (Dokumentasi memakai [0, Imax] untuk drive unipolar; BTS7960 di sini
        //  bipolar, jadi batas bawah -Imax.)
        let u_raw = -(self.kp * e + self.integral - self.kd * self.dfil);
        // Batas daya PELTIER_MAX_PCT diterapkan di sini (bukan hanya di
        // set_peltier_power) supaya anti-windup di bawah memakai batas yang sama.
        let u_lim = FPID_IMAX * (PELTIER_MAX_PCT as f32) / 100.0;
        let u = f32_clamp(u_raw, -u_lim, u_lim);

        // Anti-windup: conditional integration. Integrator dibekukan bila
        // output tersaturasi dan error akan mendorongnya lebih jauh.
        if u == u_raw || (u_raw - u) * (-e) < 0.0 {
            self.integral += self.ki * e * ts;
        }

        let pct = u / FPID_IMAX * 100.0;
        (if pct >= 0.0 { pct + 0.5 } else { pct - 0.5 }) as i16
    }
}

#[bsp::rt::entry]
fn main() -> ! {
    let board::Resources {
        pins,
        usb,
        pit,
        lpi2c1,
        lpi2c3,
        mut gpio1,
        mut gpio2,
        mut gpio3,
        mut gpio4,
        flexpwm1,
        flexpwm2,
        flexpwm4,
        ..
    } = bsp::board::t41(bsp::board::instances());

    let mut delay = Blocking::<_, { board::PERCLK_FREQUENCY }>::from_pit(pit.2);

    // ===================================================
    // USB CDC SERIAL (dua arah)
    // ===================================================
    static EP_MEMORY: EndpointMemory<1024> = EndpointMemory::new();
    static EP_STATE: EndpointState = EndpointState::max_endpoints();
    static mut USB_BUS: Option<UsbBusAllocator<BusAdapter>> = None;

    // Full-Speed (12 Mbit), bukan default High-Speed (480 Mbit) - HalfKay
    // bootloader bawaan chip (yang selalu berhasil enumerasi) juga cuma
    // Full-Speed. Kalau kabel/port kurang mendukung negosiasi High-Speed,
    // High-Speed bisa gagal total di awal enumerasi ("Invalid Device
    // Descriptor"), padahal Full-Speed jauh lebih toleran.
    let bus_adapter = BusAdapter::with_speed(usb, &EP_MEMORY, &EP_STATE, Speed::LowFull);
    // Perlu referensi 'static ke allocator supaya UsbDevice/SerialPort bisa
    // dipindah ke USB_COMM dan diakses dari interrupt USB_OTG1 di bawah.
    // Aman: hanya ditulis sekali di sini, tidak pernah dimutasi lagi setelahnya.
    #[allow(static_mut_refs)]
    let usb_bus_ref: &'static UsbBusAllocator<BusAdapter> = unsafe {
        USB_BUS = Some(UsbBusAllocator::new(bus_adapter));
        USB_BUS.as_ref().unwrap()
    };
    let serial = SerialPort::new(usb_bus_ref);
    let device = UsbDeviceBuilder::new(usb_bus_ref, UsbVidPid(0x16c0, 0x0483))
        .manufacturer("DGA")
        .product("Teensy DGA Acquisition")
        .serial_number("DGA-T41-01")
        .device_class(USB_CLASS_CDC)
        .build();

    // Aktifkan interrupt di level peripheral - tanpa ini hardware tidak
    // pernah men-trigger USB_OTG1 walau NVIC-nya di-unmask di bawah.
    device.bus().set_interrupts(true);

    cortex_m::interrupt::free(|cs| {
        *USB_COMM.borrow(cs).borrow_mut() = Some(UsbComm {
            device,
            serial,
            configured: false,
            pending_cmds: [None; 8],
            pending_head: 0,
            pending_len: 0,
            tx_line_needs_resync: false,
        });
    });

    // Paksa USB_OTG1 jalan sekali dulu supaya proses enumerasi mulai
    // dilayani interrupt sedini mungkin, baru unmask NVIC-nya.
    cortex_m::peripheral::NVIC::pend(interrupt::USB_OTG1);
    unsafe { cortex_m::peripheral::NVIC::unmask(interrupt::USB_OTG1) };

    // Tunggu device selesai enumerasi
    for _ in 0..3_000_000u32 {
        if with_usb_comm(|comm| comm.configured).unwrap_or(false) {
            break;
        }
    }

    for _ in 0..500 {
        delay.block_ms(1);
        with_usb_comm(|comm| comm.poll());
    }

    // ===================================================
    // GPIO INITIALIZATION
    // 15, 14, 41, 40, 39, 38
    // ===================================================
    // FAN (heatsink Peltier) - selalu menyala selama board hidup, tidak
    // pernah dimatikan oleh fase/mode manapun.
    let mut p15 = gpio1.output(pins.p15);
    let _ = p15.set_high();

    let mut p14 = gpio1.output(pins.p14);
    let _ = p14.set_low();

    let mut p41 = gpio1.output(pins.p41);
    let _ = p41.set_low();

    let mut p40 = gpio1.output(pins.p40);
    let _ = p40.set_low();

    let mut p39 = gpio1.output(pins.p39);
    let _ = p39.set_low();

    let mut p38 = gpio1.output(pins.p38);
    let _ = p38.set_low();

    // IR LAMP for NDIR sensor (IR12EM) — Teensy pin D22 / A8
    let mut ir_lamp = gpio1.output(pins.p22);
    let _ = ir_lamp.set_low(); // Lamp starts OFF


    // ===================================================
    // PUMP 1 - motor driver BTS7960
    // ===================================================
    let mut pump1_l_en = gpio4.output(pins.p5);
    let _ = pump1_l_en.set_low(); // Disabled at boot

    let mut pump1_r_en = gpio4.output(pins.p4);
    let _ = pump1_r_en.set_low(); // Disabled at boot

    let (mut pwm4, (_pwm4_sm0, _pwm4_sm1, mut pwm4_sm2, _pwm4_sm3)) = flexpwm4;
    pwm4_sm2.set_clock_select(flexpwm::ClockSelect::Ipg);
    pwm4_sm2.set_prescaler(flexpwm::Prescaler::Prescaler1);
    pwm4_sm2.set_pair_operation(flexpwm::PairOperation::Independent);
    pwm4_sm2.set_load_mode(flexpwm::LoadMode::reload_full());
    pwm4_sm2.set_load_frequency(1);
    pwm4_sm2.set_initial_count(&pwm4, i16::MIN);
    pwm4_sm2.set_value(flexpwm::FULL_RELOAD_VALUE_REGISTER, i16::MAX);

    let pump1_lpwm_out = flexpwm::Output::new_b(pins.p3);
    let pump1_rpwm_out = flexpwm::Output::new_a(pins.p2);
    pump1_lpwm_out.set_turn_on(&pwm4_sm2, i16::MIN);
    pump1_rpwm_out.set_turn_on(&pwm4_sm2, i16::MIN);

    pwm4_sm2.set_load_ok(&mut pwm4);
    pwm4_sm2.set_running(&mut pwm4, true);

    let mut set_pump1_pwm = |permille: u16| {
        // Swap: Matikan RPWM, jalankan LPWM untuk membalik arah putaran
        pump1_rpwm_out.set_output_enable(&mut pwm4, false);
        if permille == 0 {
            pump1_lpwm_out.set_output_enable(&mut pwm4, false);
            let _ = pump1_l_en.set_low(); // Disable bridge
            let _ = pump1_r_en.set_low();
        } else {
            let _ = pump1_l_en.set_high(); // Enable bridge
            let _ = pump1_r_en.set_high();
            pump1_lpwm_out.set_turn_off(&pwm4_sm2, pwm_permille_to_turn_off(permille));
            pwm4_sm2.set_load_ok(&mut pwm4);
            pump1_lpwm_out.set_output_enable(&mut pwm4, true);
        }
    };

    set_pump1_pwm(0);

    // ===================================================
    // PELTIER
// PELTIER - motor driver BTS7960 (half-bridge ganda)
    //   L_EN  -> D9   (enable jembatan kiri, digital)
    //   R_EN  -> D8   (enable jembatan kanan, digital)
    //   LPWM  -> D7   (PWM arah "kiri", FLEXPWM1 SM3 channel B)
    //   RPWM  -> D6   (PWM arah "kanan", FLEXPWM2 SM2 channel A)
    // Hanya salah satu dari LPWM/RPWM yang aktif (>0%) pada satu waktu -
    // itu yang menentukan arah arus ke Peltier (panas/dingin tergantung
    // polaritas pemasangan Peltier ke output OUT1/OUT2 modul BTS7960).
    // ===================================================
    let mut peltier_l_en = gpio2.output(pins.p9);
    let _ = peltier_l_en.set_low(); // Disabled at boot

    let mut peltier_r_en = gpio2.output(pins.p8);
    let _ = peltier_r_en.set_low(); // Disabled at boot

    let (mut pwm1, (_pwm1_sm0, _pwm1_sm1, _pwm1_sm2, mut pwm1_sm3)) = flexpwm1;
    let (mut pwm2, (_pwm2_sm0, _pwm2_sm1, mut pwm2_sm2, _pwm2_sm3)) = flexpwm2;

    // Konfigurasi submodule: clock IPG (150 MHz) tanpa prescaler, counter
    // dijalankan PELTIER_PWM_PERIOD hitungan (15 kHz), channel A/B
    // independen (bukan pasangan komplementer).
    pwm1_sm3.set_clock_select(flexpwm::ClockSelect::Ipg);
    pwm1_sm3.set_prescaler(flexpwm::Prescaler::Prescaler1);
    pwm1_sm3.set_pair_operation(flexpwm::PairOperation::Independent);
    pwm1_sm3.set_load_mode(flexpwm::LoadMode::reload_full());
    pwm1_sm3.set_load_frequency(1);
    pwm1_sm3.set_initial_count(&pwm1, i16::MIN);
    pwm1_sm3.set_value(flexpwm::FULL_RELOAD_VALUE_REGISTER, PELTIER_PWM_RELOAD);

    pwm2_sm2.set_clock_select(flexpwm::ClockSelect::Ipg);
    pwm2_sm2.set_prescaler(flexpwm::Prescaler::Prescaler1);
    pwm2_sm2.set_pair_operation(flexpwm::PairOperation::Independent);
    pwm2_sm2.set_load_mode(flexpwm::LoadMode::reload_full());
    pwm2_sm2.set_load_frequency(1);
    pwm2_sm2.set_initial_count(&pwm2, i16::MIN);
    pwm2_sm2.set_value(flexpwm::FULL_RELOAD_VALUE_REGISTER, PELTIER_PWM_RELOAD);

    let lpwm_out = flexpwm::Output::new_b(pins.p7);
    let rpwm_out = flexpwm::Output::new_a(pins.p6);
    lpwm_out.set_turn_on(&pwm1_sm3, i16::MIN);
    rpwm_out.set_turn_on(&pwm2_sm2, i16::MIN);

    pwm1_sm3.set_load_ok(&mut pwm1);
    pwm2_sm2.set_load_ok(&mut pwm2);
    pwm1_sm3.set_running(&mut pwm1, true);
    pwm2_sm2.set_running(&mut pwm2, true);

    // set_peltier_power(power): power dalam persen, SELALU dibatasi
    // -PELTIER_MAX_PCT..=PELTIER_MAX_PCT apa pun sumbernya (PID, PWR= manual,
    // SAFETY_COOL/HEAT), lalu di-ramp.
    //   0        = Peltier mati (LPWM & RPWM off)
    //   1..MAX   = arah "kanan" (RPWM) sebesar |power|%
    //   -MAX..-1 = arah "kiri"  (LPWM) sebesar |power|%
    let mut peltier_last: i16 = 0;
    let mut set_peltier_power = |power: i16| {
        let mut power = power.clamp(-PELTIER_MAX_PCT, PELTIER_MAX_PCT);
        // Ramp: kenaikan |power| dibatasi PELTIER_RAMP_STEP per pemanggilan.
        // Penurunan dan mati (0) langsung. Balik arah selalu lewat 0 dulu.
        if power != 0 {
            if peltier_last != 0 && (power > 0) != (peltier_last > 0) {
                power = 0;
            } else {
                let sign: i16 = if power > 0 { 1 } else { -1 };
                let limit = peltier_last.abs() + PELTIER_RAMP_STEP;
                if power.abs() > limit {
                    power = sign * limit;
                }
            }
        }
        peltier_last = power;
        let (left_pct, right_pct) = if power >= 0 {
            (0u16, power as u16)
        } else {
            ((-power) as u16, 0u16)
        };

        if left_pct == 0 && right_pct == 0 {
            // Power = 0: matikan semua, termasuk EN
            lpwm_out.set_output_enable(&mut pwm1, false);
            rpwm_out.set_output_enable(&mut pwm2, false);
            let _ = peltier_l_en.set_low(); // Disable bridge
            let _ = peltier_r_en.set_low();
        } else {
            // Power != 0: nyalakan EN dulu, baru set PWM
            let _ = peltier_l_en.set_high(); // Enable bridge
            let _ = peltier_r_en.set_high();

            if left_pct == 0 {
                lpwm_out.set_output_enable(&mut pwm1, false);
            } else {
                lpwm_out.set_turn_off(&pwm1_sm3, peltier_permille_to_turn_off(left_pct * 10));
                pwm1_sm3.set_load_ok(&mut pwm1);
                lpwm_out.set_output_enable(&mut pwm1, true);
            }

            if right_pct == 0 {
                rpwm_out.set_output_enable(&mut pwm2, false);
            } else {
                rpwm_out.set_turn_off(&pwm2_sm2, peltier_permille_to_turn_off(right_pct * 10));
                pwm2_sm2.set_load_ok(&mut pwm2);
                rpwm_out.set_output_enable(&mut pwm2, true);
            }
        }
    };

    // Pastikan Peltier mati saat boot, sampai kontrol otomatis di bawah
    // mengambil alih.
    set_peltier_power(0);

    // ===================================================
    // KONTROL PELTIER - Fuzzy-PID (lihat struct FuzzyPid) berbasis suhu
    // chamber, periode sampel Ts = 1 s.
    //   output compute() > 0  -> COOL (polaritas "kanan"/RPWM)
    //   output compute() < 0  -> HEAT (polaritas "kiri"/LPWM)
    //
    // Polaritas ini sudah dikonfirmasi terbalik dari asumsi awal (RPWM
    // ternyata mendinginkan, LPWM ternyata memanaskan) - kalau nanti
    // wiring Peltier ke OUT1/OUT2 BTS7960 diganti, cukup tukar lagi tanda
    // output di set_peltier_power, tidak perlu ubah logika kontrolnya.
    // ===================================================
    let mut setpoint_c: f32 = 25.0;
    let mut prev_setpoint_c: f32 = 25.0;
    #[allow(unused_assignments)]
    let mut fuzzy_pid = FuzzyPid::new(FPID_KP0, FPID_KI0, FPID_KD0);
    // true selama controller otomatis berjalan terus-menerus; false saat mode
    // manual / setpoint <= 0, supaya state di-reset ketika kembali aktif.
    let mut fuzzy_active: bool = false;

    let mut phase_mode: &str = "OFF";
    let mut cycle_number: u16 = 0;
    let mut pump1_pwm_val: u16 = 500; // default 50%
    let mut heartbeat_countdown_ms: u16 = 5000;
    let mut watchdog_tripped = false;

    let mut setpoint_rx_buf = [0u8; 48];
    let mut setpoint_rx_len: usize = 0;

    let mut manual_pwr_mode: bool = false;
    let mut manual_pwr_val: i16 = 0;

    macro_rules! my_usb_delay_ms {
        ($delay_ms:expr) => {{
            for _ in 0..$delay_ms {
                delay.block_ms(1);
                process_usb_commands!(
                    &mut setpoint_rx_buf, &mut setpoint_rx_len,
                    setpoint_c, phase_mode, cycle_number, pump1_pwm_val,
                    manual_pwr_mode, manual_pwr_val,
                    heartbeat_countdown_ms,
                    watchdog_tripped,
                    set_pump1_pwm, p41, p39, p40, p14, p38
                );
                if phase_mode != "OFF" {
                    heartbeat_countdown_ms = heartbeat_countdown_ms.saturating_sub(1);
                    if heartbeat_countdown_ms == 0 && !watchdog_tripped {
                        phase_mode = "OFF";
                        let _ = p14.set_low();
                        let _ = p38.set_low();
                        let _ = p39.set_low();
                        let _ = p40.set_low();
                        let _ = p41.set_low();
                        set_pump1_pwm(0);
                        watchdog_tripped = true;
                        usb_println!("SYSTEM_WATCHDOG=TRIPPED");
                    }
                } else {
                    heartbeat_countdown_ms = 5000;
                }
            }
        }};
    }

    // ===================================================
    // NDIR state machine + filters (IR12EM hydrocarbon sensor)
    // ===================================================
    let mut ndir = NdirState::new(NDIR_BASELINE_CYCLES);
    let mut ndir_act_cf = NdirChannelFilter::new(NDIR_RAW_EMA_ALPHA);
    let mut ndir_ref_cf = NdirChannelFilter::new(NDIR_RAW_EMA_ALPHA);
    let mut ndir_proc_filt = NdirProcessedFilter::new(NDIR_PROC_EMA_ALPHA);

    // ===================================================
    // EMA Filters for MOX Sensors (MQ & TGS series)
    // ===================================================
    // Index map:
    // ADS0: 0=mq2, 1=mq3, 2=mq4, 3=mq5
    // ADS1: 4=mq6, 5=mq7, 6=mq8, 7=mq135
    // ADS2: 8=tgs2600, 9=tgs2611, 10=tgs2610, 11=tgs822
    // ADS3: 12=tgs813, 13=mq9
    let mut mox_filters = [NdirEma::new(MOX_EMA_ALPHA); 14];
    mox_filters[10] = NdirEma::new(0.02); // Extra low-pass EMA filter specifically for TGS2610 ripple

    // ===================================================
    // SYSTEM LED
    // RUN = 31 (gpio3), ERROR = 32 (gpio2)
    // ===================================================
    let mut led_run = gpio3.output(pins.p31);
    let _ = led_run.set_low();

    let mut led_error = gpio2.output(pins.p32);
    let _ = led_error.set_low();

    // ===================================================
    // I2C INITIALIZATION
    // SDA=18, SCL=19, 400 kHz
    // ===================================================
    let i2c = board::lpi2c(
        lpi2c1,
        pins.p19, // SCL
        pins.p18, // SDA
        board::Lpi2cClockSpeed::KHz400,
    );

    let i2c_bus = shared_bus::BusManagerSimple::new(i2c);
    let mut pca_i2c = i2c_bus.acquire_i2c();
    let adc_i2c = i2c_bus.acquire_i2c();

    const PCA_ADDR: u8 = 0x70;

    // ===================================================
    // I2C1 INITIALIZATION (bus kedua, terpisah dari i2c0 di atas)
    // SDA=17, SCL=16, 400 kHz
    // Dipakai untuk: SHT31 kedua + 2x sensor arus INA226
    // ===================================================
    let i2c1 = board::lpi2c(
        lpi2c3,
        pins.p16, // SCL
        pins.p17, // SDA
        board::Lpi2cClockSpeed::KHz400,
    );
    let i2c1_bus = shared_bus::BusManagerSimple::new(i2c1);

    // SHT31 (bus i2c1) - pin ADDR di-jumper ke VCC => alamat 0x45
    const SHT31_ADDR: u8 = 0x45;

    // Pemetaan sensor INA226 pada I2C1
    // Indeks 0 / INA1 / 0x41 mengukur suplai aktuator (A0 ke VCC, A1 ke GND).
    // Indeks 1 / INA2 / 0x40 mengukur suplai sensor dan MCU (A0 dan A1 ke GND).
    // Pertahankan urutan ini pada konfigurasi, kalibrasi, dan keluaran SAMPLE.
    const INA226_ADDR: [u8; 2] = [0x41, 0x40];

    // Kedua kanal menggunakan skala 0,5 mA per hitungan dengan asumsi shunt R005.
    // CAL = 0,00512 / (0,0005 A × 0,005 ohm) = 2048.
    // Rentang register bertanda sekitar ±16,38 A sebelum koreksi perangkat lunak.
    // Jika shunt berubah, hitung ulang CURRENT_LSB dan CAL untuk kanal terkait.
    const INA226_BUS_LSB: f32 = 0.00125; // 1.25 mV / bit (tetap, sesuai datasheet)

    let mut ina226_i2c = i2c1_bus.acquire_i2c();

    // Scan sekali di startup untuk memastikan alamat fisik yang benar-benar ACK
    // di bus i2c1 ini (jangan cuma andalkan asumsi posisi jumper A0/A1).
    // PENTING: pakai write 1 byte dummy, bukan 0 byte - write kosong pada HAL
    // i2c ini tidak selalu sempat mendeteksi NACK fase alamat sebelum STOP
    // dikirim, sehingga hasilnya bisa ACK palsu di hampir semua alamat.
    usb_println!("I2C1 scan:");
    for addr in 0x03u8..=0x77u8 {
        if embedded_hal::blocking::i2c::Write::write(&mut ina226_i2c, addr, &[0x00]).is_ok() {
            usb_println!("  addr {:#04x}: ACK", addr);
        }
    }

// ina226_ok hanya untuk laporan awal. Setiap kanal diperiksa lagi saat akuisisi.
    let mut ina226_ok = [false; 2];
    for i in 0..2 {
        let addr = INA226_ADDR[i];
        ina226_ok[i] = ina226_init(&mut ina226_i2c, addr, INA226_CONFIG[i]);
    }

    macro_rules! select_pca {
        ($channel:expr) => {
            let _ = pca_i2c.write(PCA_ADDR, &[1 << $channel]);
            my_usb_delay_ms!(5);
        };
    }

    let mut adc = Ads1x1x::new_ads1115(adc_i2c, SlaveAddr::default());
    let mut ads_ok = [false; 4];

    // ADS0
    select_pca!(0);
    if adc.set_full_scale_range(FullScaleRange::Within4_096V).is_ok() {
        ads_ok[0] = true;
    }

    // ADS1
    select_pca!(1);
    if adc.set_full_scale_range(FullScaleRange::Within4_096V).is_ok() {
        ads_ok[1] = true;
    }

    // ADS2
    select_pca!(2);
    if adc.set_full_scale_range(FullScaleRange::Within4_096V).is_ok() {
        ads_ok[2] = true;
    }

    // ADS3
    select_pca!(3);
    if adc.set_full_scale_range(FullScaleRange::Within4_096V).is_ok() {
        ads_ok[3] = true;
    }

    // ===================================================
    // ADS1115 FLOW SENSOR (MPXV7002DP) — bus I2C1 (pin 16/17)
    // Sensor diferensial tekanan MPXV7002DP:
    //   - VIN = 5V, output 0.5V..4.5V untuk -2kPa..+2kPa
    //   - Transfer function: Vout = Vs*(0.2*P + 0.5)
    //     → P(kPa) = (Vout/Vs - 0.5) / 0.2
    //   - ADS1115 alamat default 0x48, channel A0
    //   - FSR ±4.096V supaya bisa baca 0..4.5V output sensor
    //
    // Konversi ke flow (L/min) menggunakan Bernoulli:
    //   v = sqrt(2 * |dP| / rho_air)  [m/s]
    //   Q = v * A_tube * 60000        [L/min]
    //   rho_air ≈ 1.225 kg/m3
    //   A_tube untuk ID=6mm = pi*(0.003)^2 ≈ 2.827e-5 m2
    // ===================================================
    let flow_adc_i2c = i2c1_bus.acquire_i2c();
    let mut flow_adc = Ads1x1x::new_ads1115(flow_adc_i2c, SlaveAddr::default());
    let flow_adc_ok = flow_adc.set_full_scale_range(FullScaleRange::Within4_096V).is_ok();

    // EMA filter untuk menstabilkan pembacaan flow
    let mut flow_ema = NdirEma::new(0.25);

    // Konstanta Orifice Plate (D = 7mm, d = 1.5mm)
    const FLOW_PIPE_D_M: f32 = 0.007; // 7 mm (Diameter pipa)
    const FLOW_ORIFICE_D_M: f32 = 0.0015; // 1.5 mm (Diameter lubang orifice)
    const FLOW_ORIFICE_BETA: f32 = FLOW_ORIFICE_D_M / FLOW_PIPE_D_M; // 0.2142857
    const FLOW_ORIFICE_BETA4: f32 = FLOW_ORIFICE_BETA * FLOW_ORIFICE_BETA * FLOW_ORIFICE_BETA * FLOW_ORIFICE_BETA;
    const FLOW_ORIFICE_A2: f32 = 3.14159265 * (FLOW_ORIFICE_D_M / 2.0) * (FLOW_ORIFICE_D_M / 2.0); // 1.767e-6 m^2
    const FLOW_ORIFICE_CD: f32 = 0.62; // Koefisien discharge standar untuk orifice
    const FLOW_RHO_AIR: f32 = 1.225; // kg/m3 at STP
    const FLOW_VS: f32 = 5.0; // Tegangan suplai MPXV7002DP

    // ===================================================
    // Auto-Zero Calibration untuk Flow Sensor
    // Sensor sering memiliki offset (tidak persis 2.5V saat 0 kPa)
    // ===================================================
    let mut flow_zero_voltage = 0.5 * FLOW_VS; // Default ideal 2.5V
    if flow_adc_ok {
        // Beri waktu sensor stabil dan lakukan dummy read
        delay.block_ms(100);
        let _ = nb::block!(flow_adc.read(ChannelSelection::SingleA0));
        delay.block_ms(50);

        let mut sum_raw = 0i32;
        let mut samples = 0;
        for _ in 0..32 {
            if let Ok(raw) = nb::block!(flow_adc.read(ChannelSelection::SingleA0)) {
                sum_raw += raw.max(0) as i32;
                samples += 1;
            }
            delay.block_ms(5);
        }
        if samples > 0 {
            let avg_raw = sum_raw as f32 / samples as f32;
            flow_zero_voltage = avg_raw * (4.096 / 32768.0);
        }
    }

    // ===================================================
    // SYSTEM STATUS
    // D31 = nyala selama sistem berjalan (heartbeat)
    // D32 = nyala kalau ada sensor ADS yang gagal init
    // ===================================================
    let _ = led_run.set_high();
    if ads_ok[0] && ads_ok[1] && ads_ok[2] && ads_ok[3] {
        let _ = led_error.set_low();
    } else {
        let _ = led_error.set_high();
    }

    usb_println!("SYSTEM READY");
    for i in 0..4 {
        usb_println!("ADS{}: {}", i, if ads_ok[i] { "OK" } else { "ERROR" });
    }
    for i in 0..2 {
        usb_println!(
            "INA226_{} (addr {:#x}): {}",
            i + 1,
            INA226_ADDR[i],
            if ina226_ok[i] { "OK" } else { "ERROR" }
        );
    }
    usb_println!("FLOW ADS1115 (addr 0x48): {}", if flow_adc_ok { "OK" } else { "ERROR" });
    if flow_adc_ok {
        usb_println!("FLOW ZERO OFFSET = {:.4} V", flow_zero_voltage);
    }
    usb_println!("");

    let mut read_ads_raw = |ch: ChannelSelection| -> i16 {
        nb::block!(adc.read(ch)).unwrap_or(0)
    };

    let mut ina2_ema: Option<f32> = None;
    let mut ina2_cycle: u16 = cycle_number;
    let mut sample_sequence: u32 = 0;
    loop {
        // NDIR CYCLE — one ON/OFF pair per loop iteration
        // Lamp ON → 125 ms → read ACT/REF → lamp OFF → 125 ms → read ACT/REF → process
            // Results stored in ndir_* vars, output with other sensors below.
            // ===================================================
            let mut _ndir_ratio:      f32 = 0.0;
            let mut ndir_ratio_f:    f32 = 0.0;
            let mut ndir_baseline:   f32 = 0.0;
            let mut _ndir_response:   f32 = 0.0;
            let mut ndir_response_f: f32 = 0.0;
            let mut _ndir_abs:        f32 = 0.0;
            let mut ndir_abs_f:      f32 = 0.0;
            let mut ndir_valid = false;
            let mut ndir_bl_ready = false;

            if ads_ok[3] {
                // Run 4 NDIR cycles (125ms ON, 125ms OFF) to make up ~1 second.
                // This keeps the lamp thermally oscillating continuously at 4 Hz,
                // while the rest of the sensors are reported at 1 Hz.
                for _ in 0..4 {
                    // ── ON phase ──────────────────────────────────────
                    let _ = ir_lamp.set_high();
                    my_usb_delay_ms!(NDIR_HALF_PERIOD_MS);

                    select_pca!(3);
                    let ndir_act_on_raw = read_ads_raw(ChannelSelection::SingleA1).max(0) as u16;
                    let ndir_ref_on_raw = read_ads_raw(ChannelSelection::SingleA2).max(0) as u16;

                    // Filter ON readings (Median5 → EMA)
                    ndir_act_cf.update(ndir_act_on_raw);
                    ndir_ref_cf.update(ndir_ref_on_raw);
                    let act_on_f = ndir_act_cf.filt_u16();
                    let ref_on_f = ndir_ref_cf.filt_u16();

                    // Store ON sample in state machine
                    ndir.capture_on(act_on_f, ref_on_f);

                    // ── OFF phase ─────────────────────────────────────
                    let _ = ir_lamp.set_low();
                    my_usb_delay_ms!(NDIR_HALF_PERIOD_MS);

                    select_pca!(3);
                    let ndir_act_off_raw = read_ads_raw(ChannelSelection::SingleA1).max(0) as u16;
                    let ndir_ref_off_raw = read_ads_raw(ChannelSelection::SingleA2).max(0) as u16;

                    // Filter OFF readings
                    ndir_act_cf.update(ndir_act_off_raw);
                    ndir_ref_cf.update(ndir_ref_off_raw);
                    let act_off_f = ndir_act_cf.filt_u16();
                    let ref_off_f = ndir_ref_cf.filt_u16();

                    // ── Process pair ──────────────────────────────────
                    if let Some(s) = ndir.capture_off_and_process(act_off_f, ref_off_f) {
                        let fp = ndir_proc_filt.update(
                            s.ratio, s.response_pct, s.baseline_ratio,
                        );
                        _ndir_ratio      = s.ratio;
                        ndir_ratio_f    = fp.ratio_filt;
                        ndir_baseline   = s.baseline_ratio;
                        _ndir_response   = s.response_pct;
                        ndir_response_f = fp.response_filt;
                        _ndir_abs        = fp.abs_raw;
                        ndir_abs_f      = fp.abs_filt;
                        ndir_valid = true;
                        ndir_bl_ready = s.baseline_ready;
                    }
                }
            } else {
                // If NDIR sensor is offline, simulate the 1-second delay so the loop cadence is intact
                my_usb_delay_ms!(1000);
            }

            // SENSOR VARIABLES (Raw i16)
            let mut mq2 = 0i16;
            let mut mq3 = 0i16;
            let mut mq4 = 0i16;
            let mut mq5 = 0i16;

            let mut mq6 = 0i16;
            let mut mq7 = 0i16;
            let mut mq8 = 0i16;
            let mut mq135 = 0i16;

            let mut tgs2600 = 0i16;
            let mut tgs2611 = 0i16;
            let mut tgs2610 = 0i16;
            let mut tgs822 = 0i16;

            let mut tgs813 = 0i16;
            let mut ir12emact = 0i16;
            let mut ir12emref = 0i16;
            let mut mq9 = 0i16;

            // ADS0
            if ads_ok[0] {
                select_pca!(0);
                mq2 = mox_filters[0].update_i16(read_ads_raw(ChannelSelection::SingleA0));
                mq3 = mox_filters[1].update_i16(read_ads_raw(ChannelSelection::SingleA1));
                mq4 = mox_filters[2].update_i16(read_ads_raw(ChannelSelection::SingleA2));
                mq5 = mox_filters[3].update_i16(read_ads_raw(ChannelSelection::SingleA3));
            }

            // ADS1
            if ads_ok[1] {
                select_pca!(1);
                mq6   = mox_filters[4].update_i16(read_ads_raw(ChannelSelection::SingleA0));
                mq7   = mox_filters[5].update_i16(read_ads_raw(ChannelSelection::SingleA1));
                mq8   = mox_filters[6].update_i16(read_ads_raw(ChannelSelection::SingleA2));
                mq135 = mox_filters[7].update_i16(read_ads_raw(ChannelSelection::SingleA3));
            }

            // ADS2
            if ads_ok[2] {
                select_pca!(2);
                tgs2600 = mox_filters[8].update_i16(read_ads_raw(ChannelSelection::SingleA0));
                tgs2611 = mox_filters[9].update_i16(read_ads_raw(ChannelSelection::SingleA1));
                tgs2610 = mox_filters[10].update_i16(read_ads_raw(ChannelSelection::SingleA2));
                tgs822  = mox_filters[11].update_i16(read_ads_raw(ChannelSelection::SingleA3));
            }

            // ADS3
            if ads_ok[3] {
                select_pca!(3);
                tgs813    = mox_filters[12].update_i16(read_ads_raw(ChannelSelection::SingleA0));
                ir12emact = read_ads_raw(ChannelSelection::SingleA1);
                ir12emref = read_ads_raw(ChannelSelection::SingleA2);
                mq9       = mox_filters[13].update_i16(read_ads_raw(ChannelSelection::SingleA3));
            }

            // SHT30-D read
            let mut sht30_ok = false;
            let mut sht30_temp_raw = 0.0;
            let mut sht30_temp = 0.0;
            let mut sht30_hum = 0.0;
            let mut sht_i2c = i2c_bus.acquire_i2c();

            // Non-aktifkan semua channel PCA agar tidak ada interferensi di bus utama
            let _ = sht_i2c.write(0x70, &[0x00]);
            my_usb_delay_ms!(5);

            // Single shot, high repeatability, clock stretching enabled (same command as the
            // known-working Arduino reference: 0x2C06)
            match sht_i2c.write(0x44, &[0x2C, 0x06]) {
                Ok(_) => {
                    my_usb_delay_ms!(20);
                    let mut buf = [0u8; 6];
                    match embedded_hal::blocking::i2c::Read::read(&mut sht_i2c, 0x44, &mut buf) {
                        Ok(_) => {
                            let st = ((buf[0] as u32) << 8) | (buf[1] as u32);
                            let srh = ((buf[3] as u32) << 8) | (buf[4] as u32);
                            sht30_temp_raw = -45.0 + 175.0 * (st as f32 / 65535.0);
                            // Terapkan offset sekali, hanya setelah pembacaan I2C berhasil.
                            sht30_temp = sht30_temp_raw + CHAMBER_TEMP_OFFSET_C;
                            sht30_hum = 100.0 * (srh as f32 / 65535.0);
                            sht30_ok = true;
                        },
                        Err(_) => usb_println!("SHT30: I2C Read failed at 0x44"),
                    }
                },
                Err(_) => usb_println!("SHT30: I2C Write failed at 0x44 (No ACK)"),
            }

            // KONTROL PELTIER - menggunakan Fuzzy PID
            let mut peltier_mode: &str = "OFF";
            if manual_pwr_mode {
                set_peltier_power(manual_pwr_val);
                peltier_mode = "MANUAL";
                fuzzy_active = false;
            } else if setpoint_c > 0.0 && !sht30_ok {
                // Pembacaan SHT30 gagal: jangan kontrol dengan suhu palsu 0.0 C
                // (akan memerintah pemanasan penuh). Peltier dimatikan dan state
                // PID di-reset supaya tidak ada lonjakan saat sensor pulih.
                set_peltier_power(0);
                peltier_mode = "SENSOR_FAIL";
                fuzzy_active = false;
            } else if setpoint_c > 0.0 {
                if !fuzzy_active || (setpoint_c - prev_setpoint_c).abs() > 0.01 {
                    fuzzy_pid.reset();
                    fuzzy_active = true;
                    prev_setpoint_c = setpoint_c;
                }
                let pwr = fuzzy_pid.compute(setpoint_c, sht30_temp, 1.0);
                set_peltier_power(pwr);
                peltier_mode = if pwr > 0 { "COOL" } else if pwr < 0 { "HEAT" } else { "IDLE" };
            } else {
                set_peltier_power(0);
                fuzzy_active = false;
            }

            // SHT31 read (bus i2c1, pin 16/17)
            let mut sht31_ok = false;
            let mut sht31_temp = 0.0;
            let mut sht31_hum = 0.0;
            let mut sht31_i2c = i2c1_bus.acquire_i2c();

            match sht31_i2c.write(SHT31_ADDR, &[0x2C, 0x06]) {
                Ok(_) => {
                    my_usb_delay_ms!(20);
                    let mut buf = [0u8; 6];
                    match embedded_hal::blocking::i2c::Read::read(&mut sht31_i2c, SHT31_ADDR, &mut buf) {
                        Ok(_) => {
                            let st = ((buf[0] as u32) << 8) | (buf[1] as u32);
                            let srh = ((buf[3] as u32) << 8) | (buf[4] as u32);
                            sht31_temp = -45.0 + 175.0 * (st as f32 / 65535.0);
                            sht31_hum = 100.0 * (srh as f32 / 65535.0);
                            sht31_ok = true;
                        },
                        Err(_) => usb_println!("SHT31: I2C Read failed at {:#x}", SHT31_ADDR),
                    }
                },
                Err(_) => usb_println!("SHT31: I2C Write failed at {:#x} (No ACK)", SHT31_ADDR),
            }

            // SAFETY LOGIC: batas SAFETY_TEMP_MIN_C (0 C) .. SAFETY_TEMP_MAX_C (55 C),
            // diatur di konstanta dekat PELTIER_MAX_PCT.
            if (sht31_ok && sht31_temp >= SAFETY_TEMP_MAX_C) || (sht30_ok && sht30_temp_raw >= SAFETY_TEMP_MAX_C) {
                set_peltier_power(100); // Paksa pendinginan penuh
                peltier_mode = "SAFETY_COOL";
                let _ = p15.set_high(); // Fan ON
                usb_println!("SAFETY: OVERHEAT! Forcing COOL.");
            } else if (sht31_ok && sht31_temp <= SAFETY_TEMP_MIN_C) || (sht30_ok && sht30_temp_raw <= SAFETY_TEMP_MIN_C) {
                set_peltier_power(-100); // Paksa pemanasan penuh
                peltier_mode = "SAFETY_HEAT";
                let _ = p15.set_high(); // Fan ON
                usb_println!("SAFETY: FREEZING! Forcing HEAT.");
            } else if (sht31_ok && sht31_hum >= 85.0) || (sht30_ok && sht30_hum >= 85.0) {
                set_peltier_power(0);
                peltier_mode = "SAFETY_OFF";
                let _ = p15.set_low(); // Fan OFF
                usb_println!("SAFETY: HUMIDITY HIGH! Peltier & Fan OFF.");
            } else {
                let _ = p15.set_high(); // Fan ON
            }

            // Pisahkan riwayat INA2 saat nomor siklus berubah.
            if ina2_cycle != cycle_number {
                ina2_cycle = cycle_number;
                ina2_ema = None;
            }
            // Siklus NDIR sudah memberi waktu untuk konversi. CVRF menentukan kesiapan data.
            // Nilai -1 dipertahankan hanya untuk kanal yang gagal atau belum siap.
            let mut ina_vbus = [INA226_INVALID; 2];
            let mut ina_current_ma = [INA226_INVALID; 2];
            let mut ina_power = [INA226_INVALID; 2];
            for i in 0..2 {
                // Coba lagi setiap siklus, termasuk untuk kanal yang tidak terdeteksi saat awal.
                let (bus_raw, current_raw) = match ina226_sample(
                    &mut ina226_i2c, INA226_ADDR[i], INA226_CONFIG[i],
                ) {
                    Some(pair) => pair,
                    None => {
                        // Jangan campurkan penanda -1 ke EMA.
                        if i == 1 {
                            ina2_ema = None;
                        }
                        continue;
                    }
                };

                let bus_voltage = bus_raw as f32 * INA226_BUS_LSB;
                let current = ina_current_a(i, current_raw, &mut ina2_ema);
                // Daya firmware memakai arus keluaran yang sama dengan telemetri.
                let power = current * bus_voltage;
                ina_vbus[i] = bus_voltage;
                ina_current_ma[i] = current * 1000.0;
                ina_power[i] = power;

            }

            // ===================================================
            // FLOW SENSOR — MPXV7002DP via ADS1115 (bus I2C1)
            // Orifice Equation: Q = Cd * A2 * sqrt(2 * dP / (rho * (1 - beta^4)))
            // ===================================================
            let mut flow_lpm: f32 = 0.0;
            if flow_adc_ok {
                let flow_raw = nb::block!(flow_adc.read(ChannelSelection::SingleA0)).unwrap_or(0);
                // ADS1115 FSR=±4.096V → LSB = 4.096/32768 = 0.000125 V/count
                let flow_voltage = flow_raw.max(0) as f32 * (4.096 / 32768.0);

                // MPXV7002DP transfer function: Vout = Vs*(0.2*P + 0.5)
                // P(kPa) = (Vout - V_zero) / (0.2 * Vs)
                let dp_kpa = (flow_voltage - flow_zero_voltage) / (0.2 * FLOW_VS);
                let mut dp_pa = dp_kpa * 1000.0; // Convert kPa to Pa

                // Deadband filter: Abaikan fluktuasi noise di bawah 3.0 Pa (sekitar ~1 L/min pada orifice ini)
                if dp_pa < 3.0 && dp_pa > -3.0 {
                    dp_pa = 0.0;
                }

                let abs_dp = if dp_pa < 0.0 { -dp_pa } else { dp_pa };
                
                // Orifice velocity term: sqrt(2 * dP / (rho * (1 - beta^4)))
                let denominator = FLOW_RHO_AIR * (1.0 - FLOW_ORIFICE_BETA4);
                let velocity_term = ndir_ln_sqrt_approx(2.0 * abs_dp / denominator);

                // Q (m^3/s) = Cd * A2 * velocity_term
                let q_m3_s = FLOW_ORIFICE_CD * FLOW_ORIFICE_A2 * velocity_term;

                // Konversi m^3/s ke L/min (x 60000)
                // Nilai flow selalu absolut (non-negatif), arah aliran tidak relevan
                flow_lpm = q_m3_s * 60000.0;

                // EMA filter
                flow_lpm = flow_ema.update(flow_lpm);
            }
            // One complete, ordered frame per acquisition loop. Keeping the
            // stream to one line avoids interleaving/truncation from dozens of
            // legacy text writes every sensor cycle.
            sample_sequence = sample_sequence.wrapping_add(1);
            usb_println!(
                "SAMPLE,{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{:.4},{:.4},{:.4},{:.4},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{},{},{}",
                cycle_number, sample_sequence,
                tgs2600, tgs2611, tgs2610, tgs822, tgs813,
                mq2, mq6, mq8, mq4, mq3, mq135, mq9, mq7, mq5,
                ir12emact, ir12emref,
                ndir_ratio_f, ndir_baseline, ndir_response_f, ndir_abs_f,
                sht30_temp, sht31_temp, sht30_hum, sht31_hum,
                flow_lpm,
                ina_vbus[0], ina_current_ma[0], ina_power[0],
                ina_vbus[1], ina_current_ma[1], ina_power[1],
                setpoint_c,
                peltier_mode,
                ndir_valid as u8,
                ndir_bl_ready as u8
            );
    }
}

/// Fast square root approximation using Newton-Raphson (2 iterations).
/// Suitable for no_std embedded without libm.
fn ndir_ln_sqrt_approx(x: f32) -> f32 {
    if x <= 0.0 { return 0.0; }
    // Initial guess using bit manipulation (fast inverse sqrt trick, inverted)
    let mut guess = x;
    let half = 0.5 * x;
    let mut i = guess.to_bits();
    i = 0x5f3759df - (i >> 1); // fast inverse sqrt seed
    guess = f32::from_bits(i);
    // Two Newton-Raphson iterations for 1/sqrt(x)
    guess = guess * (1.5 - half * guess * guess);
    guess = guess * (1.5 - half * guess * guess);
    // Return sqrt(x) = x * (1/sqrt(x))
    x * guess
}
