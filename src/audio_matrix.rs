use crate::audio;
use crate::genetic::{Evolver, Remainder};
use no_denormals::no_denormals;
use rand::random;
use rustfft::{Fft, FftDirection, algorithm::Radix4, num_complex::Complex};
use std::f32::consts::PI;

const IMPULSE_LEN: usize = 2048;
const SRATE: f32 = 44100.0;
// Priority of phase correction.
// Usually, we can correct for phase w/o negatively impacting freq.
// 0.0 if you legitimately don't care about phase.
// Since freq. is steeper, 0.75 is a sane value.
// values above 0.9 are likely to cause freq. distortion.
const PHASE_WEIGHT: f32 = 0.75;

#[derive(Debug)]
pub struct AudioMatrix {
    weights: Vec<f32>,
    size: usize,
    delay: usize,
}

impl AudioMatrix {
    pub fn new(input: &Vec<f32>) -> Self {
        let peak = audio::find_peak(input);
        let s = Self {
            delay: peak.loc,
            size: 1,
            weights: vec![1.0],
        };
        s.grow()
    }

    pub fn gen_impulse(&self) -> Vec<f32> {
        self.process(std::iter::once(1.0).chain(std::iter::repeat_n(0.0, IMPULSE_LEN - 1)))
    }

    pub fn get_weight(&self, x: usize, y: usize) -> f32 {
        self.weights[y * self.size + x]
    }

    fn process(&self, input: impl Iterator<Item = f32>) -> Vec<f32> {
        let mut output = vec![];
        unsafe {
            no_denormals(|| {
                let mut accum = vec![0.0_f32; self.size - 1];
                for samp in input {
                    let mut next_accum: Vec<f32> = vec![];
                    accum.push(samp);
                    for y in 0..self.size {
                        let mut sum = 0.0;
                        for x in 0..self.size {
                            sum += self.get_weight(x, y) * accum[x];
                        }
                        next_accum.push(sum);
                    }
                    output.push(next_accum[0]);
                    accum.clear();
                    for i in 1..next_accum.len() {
                        accum.push(next_accum[i]);
                    }
                }
            })
        };
        output
    }

    pub fn filter_and_conv(&self, input: &Vec<f32>) -> Vec<f32> {
        let filtered = self.gen_impulse();
        let conv = audio::convolute(&filtered, input);
        conv
    }

    fn phase_remainder(&self, conv: &Vec<f32>) -> f32 {
        let mut rem = 0.0;
        let peak = conv[self.delay].abs();
        if peak == 0.0 {
            return 10.0;
        }

        for (i, samp) in conv.iter().enumerate() {
            let distance = ((i as i32) - (self.delay as i32)).abs() as f32;
            if i != self.delay {
                rem += samp.abs() / peak / distance;
            }
        }
        800.0 * rem / IMPULSE_LEN as f32
    }
}

#[derive(Clone)]
pub struct AmRemainder {
    impulse: f32,
    frequency: f32,
    phase: f32,
}

impl std::fmt::Display for AmRemainder {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(
            f,
            "Impulse: {:.3}, Freq: {:.3}, Phase: {:.3}, Total: {:.4}",
            self.impulse,
            self.frequency,
            self.phase,
            self.value()
        )
    }
}

impl Remainder for AmRemainder {
    fn value(&self) -> f32 {
        self.frequency + PHASE_WEIGHT * (self.phase - self.frequency)
    }
}

impl Evolver for AudioMatrix {
    type Input = Vec<f32>;
    type Rem = AmRemainder;

    fn breed(&self, other: &Self, weight: f32) -> Self {
        AudioMatrix {
            weights: self
                .weights
                .iter()
                .zip(other.weights.iter())
                .map(|(a, b)| a + weight * (b - a))
                .collect(),
            size: self.size,
            delay: self.delay,
        }
    }

    fn mutate(&self, rem: &AmRemainder) -> Self {
        let rem = rem.value();
        let mut weights = self.weights.clone();
        let rand = |v| v + ((random::<f32>() - 0.5) * 2.0) * rem / 1.2_f32.powf(self.size as f32);
        let l = self.weights.len();
        for i in 0..l {
            weights[i] = rand(weights[i]);
        }
        Self {
            weights,
            size: self.size,
            delay: self.delay,
        }
    }

    fn grow(&self) -> Self {
        //     I
        // O [ 1 ]
        // -->
        //     A B I   --> Switch Input to last row
        // O [ X 0 0 ] --> Append zeros
        // A [ 0 0 1 ] --> Append one to end of len-2
        // B [ 0 0 0 ]
        //
        let size = self.size + 2;
        let mut weights = vec![0.0_f32; size * size];
        for y in 0..self.size {
            for x in 0..self.size {
                weights[y * size + x] = self.get_weight(x, y);
            }
        }
        weights[(size - 2) * size + size - 1] = 1.0;

        AudioMatrix {
            weights,
            size,
            delay: self.delay + 1,
        }
    }

    fn remainder(&self, input: &Self::Input) -> AmRemainder {
        let conv = self.filter_and_conv(input);
        let fft = Radix4::new(IMPULSE_LEN, FftDirection::Forward);

        let freqs = {
            let mut buffer: Vec<Complex<f32>> = conv
                .iter()
                .map(|v| Complex {
                    re: *v,
                    im: 0.0_f32,
                })
                .take(IMPULSE_LEN)
                .collect();
            fft.process(&mut buffer);
            buffer
        };

        let mut amp_err = 0.0;
        let mut phase_err = 0.0;
        let freq_step = SRATE / 2.0 / IMPULSE_LEN as f32;
        for i in 1..freqs.len() {
            let freq = (i as f32) * freq_step;
            let phase_target = (self.delay as f32 * ((i as f32) / IMPULSE_LEN as f32)) * 2.0 * PI;
            let phase_target = 2.0 * PI - phase_target % (2.0 * PI);
            // -50.0dB is what I will consider the floor of the noise weighting.
            let prio = (audio::a_weight(freq) + 50.0).max(0.0) / 50.0;
            let (r, theta) = freqs[i].to_polar();
            if r.is_nan() {
                amp_err += 100.0;
                phase_err += 100.0;
            } else {
                // let db_diff = audio::to_db(r) - audio::to_db(5.0);
                let diff = (r - 5.0).abs();
                // peaks that are overloud are double weighted
                amp_err += if diff < 0.0 {
                    -diff * prio / 2.0
                } else {
                    diff * prio / 2.0
                };
                phase_err += 4.0
                    * (phase_target - theta)
                        .abs()
                        .min((phase_target - theta - 2.0 * PI).abs())
                    / PI;
                //                dbg!(freq, theta, phase_target, phase_err);
            }
        }

        AmRemainder {
            frequency: amp_err / IMPULSE_LEN as f32,
            phase: phase_err / IMPULSE_LEN as f32,
            impulse: self.phase_remainder(&conv),
        }
    }
}
