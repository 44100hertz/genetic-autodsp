#[derive(Debug)]
pub struct PeakLoc {
    pub loc: usize,
    pub value: f32,
}

pub fn find_peak(buf: &Vec<f32>) -> PeakLoc {
    let mut max = 0.0_f32;
    let mut max_loc = 0;
    for i in 0..buf.len() {
        if buf[i].abs() > max.abs() {
            max = buf[i];
            max_loc = i;
        }
    }
    PeakLoc {
        loc: max_loc,
        value: max,
    }
}

pub fn convolute(buf: &Vec<f32>, kernel: &Vec<f32>) -> Vec<f32> {
    let buf = {
        let mut b = buf.clone();
        b.reverse();
        b
    };
    let mut out = vec![0.0; buf.len()];
    for i in 0..buf.len() {
        let mut sum = 0.0_f32;
        for j in 0..kernel.len() {
            if i >= j {
                sum += kernel[j] * buf.get(buf.len() - i + j - 1).unwrap_or(&0.0_f32);
            }
        }
        out[i] = sum;
    }
    out
}

pub fn pcm16le_to_float32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|b| (b[1] as i16) << 8 | b[0] as i16)
        .map(|b| b as f32 / std::i16::MAX as f32)
        .collect()
}

pub fn float32_to_pcm16le(buf: &Vec<f32>) -> Vec<u8> {
    let peak = find_peak(buf);
    buf.iter()
        .flat_map(|samp| {
            let samp = (samp * std::i16::MAX as f32 / peak.value) as i32;
            [samp as u8, (samp >> 8) as u8]
        })
        .collect()
}

// https://en.wikipedia.org/wiki/ITU-R_468_noise_weighting
pub fn a_weight(f: f32) -> f32 {
    let h_1 = -4.737338981378384e-24 * f.powi(6) + 2.043828333606125e-15 * f.powi(4)
        - 1.363894795463638e-7 * f.powi(2)
        + 1.0;
    let h_2 = 1.306612257412824e-19 * f.powi(5) - 2.118150887518656e-11 * f.powi(3)
        + 5.559488023498642e-4 * f;
    let ritu = 1.246332637532143e-4 * f / (h_1.powi(2) + h_2.powi(2)).sqrt();
    18.2 + 20.0 * ritu.log10()
}

pub fn to_db(a: f32) -> f32 {
    a.log10() * 10.0
}

pub fn from_db(a: f32) -> f32 {
    (a / 10.0).powf(10.0)
}

#[test]
fn test_a_weight() {
    let expect: [(f32, f32); 21] = [
        (31.5, -29.9),
        (63.0, -23.9),
        (100.0, -19.8),
        (200.0, -13.8),
        (400.0, -7.8),
        (800.0, -1.9),
        (1000.0, 0.0),
        (2000.0, 5.6),
        (3150.0, 9.0),
        (4000.0, 10.5),
        (5000.0, 11.7),
        (6300.0, 12.2),
        (7100.0, 12.0),
        (8000.0, 11.4),
        (9000.0, 10.1),
        (10000.0, 8.1),
        (12500.0, 0.0),
        (14000.0, -5.3),
        (16000.0, -11.7),
        (20000.0, -22.2),
        (31500.0, -42.7),
    ];

    for (freq, db) in expect {
        assert!((a_weight(freq) - db) < 1.0);
    }
}

#[test]
fn test_1samp_convolution() {
    let res = convolute(&vec![1.0, 0.0, 0.0], &vec![0.5, 0.6, 0.7]);
    let expect = vec![0.5_f32, 0.6, 0.7];
    for (a, b) in res.into_iter().zip(expect) {
        assert_eq!(a, b);
    }
}

#[test]
fn test_2samp_convolution() {
    let res = convolute(&vec![1.0, 1.0, 0.0, 0.0], &vec![0.5, 0.6, 0.7]);
    let expect = vec![0.5_f32, 1.1, 1.3, 0.7];
    for (a, b) in res.into_iter().zip(expect) {
        assert_eq!(a, b);
    }
}
