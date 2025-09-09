use crate::audio;
use crate::genetic::Evolver;
use rand::random;
use rustfft::{Fft, FftDirection, algorithm::Radix4, num_complex::Complex};

const IMPULSE_LEN: usize = 512;
const SRATE: f32 = 44100.0;
// set to 0.0 for pure frequency response mode. Not reccommended.
// set to 0.25 for standard speakers
// set to 0.5 for irregular speaker placement or odd rooms
// set to 1.0 for absolute phase-only mode. Don't even try it.
const PHASE_WEIGHT: f32 = 0.25;
// set to 0.0 for purely equal-loudness contour. Small speakers.
// set to 0.5 for typical speaker
// set to 1.0 if you only care about bass. Lmao
const BASS_PRIORITY: f32 = 0.5;
// checks for fitness with a pure impulse response
// determines high treble efficiently
const TREBLE_PRIORITY: f32 = 0.25;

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
        let mut accum = vec![0.0_f32; self.size - 1];
        let mut output = vec![];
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
            if i != self.delay {
                rem += samp.abs() / peak;
            }
        }
        20.0 * rem / IMPULSE_LEN as f32
    }
}

impl Evolver for AudioMatrix {
    type Input = Vec<f32>;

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

    fn mutate(&self, rem: f32) -> Self {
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

    // fn remainder(&self, input: &Self::Input) -> Result<f32, ()> {
    // }
    //
    fn remainder(&self, input: &Self::Input) -> f32 {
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

        let mut rem = 0.0;
        for i in 1..freqs.len() {
            let freq = SRATE * (i as f32) / 2.0 / IMPULSE_LEN as f32;
            let loudness = (audio::a_weight(freq) + 30.0).max(0.0) / 30.0;
            let bass_level = (1.0 - freq / 150.0).max(0.0) * 1000.0;
            let prio = loudness + BASS_PRIORITY * (bass_level - loudness);
            let (r, theta) = freqs[i].to_polar();
            if r.is_nan() {
                rem += 50.0 * prio;
            } else {
                //rem += weight * (r - 5.0).abs();
                let db_diff = audio::to_db(r) - audio::to_db(5.0);
                // peaks that are overloud are double weighted
                let amp_err = if db_diff < 0.0 {
                    -db_diff / 4.0 * prio
                } else {
                    db_diff / 2.0 * prio
                };
                let phase_err = prio * theta.abs() / std::f32::consts::PI / 2.0;
                rem += amp_err + PHASE_WEIGHT * (phase_err - amp_err);
            }
        }
        rem = rem / IMPULSE_LEN as f32;
        if TREBLE_PRIORITY > 0.0 {
            let treble_rem = self.phase_remainder(&conv);
            return rem + TREBLE_PRIORITY * (treble_rem - rem);
        }
        rem
    }
}
