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
    let mut out = vec![0.0; buf.len()];
    for i in 0..buf.len() {
        let mut sum = 0.0_f32;
        for j in 0..kernel.len() {
            if i >= j {
                sum += kernel[j] * buf.get(i - j).unwrap_or(&0.0_f32);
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
