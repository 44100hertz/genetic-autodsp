mod audio;
mod audio_matrix;
mod genetic;
use crate::audio_matrix::AudioMatrix;

fn main() -> std::io::Result<()> {
    let input = audio::pcm16le_to_float32(include_bytes!("../res/spkr1.pcm"));
    let adam = AudioMatrix::new(&input);
    let out = genetic::evolve(adam, 500, 30, 3, input.clone());
    let out_impulse = out.gen_impulse().unwrap();
    let final_out = out.filter_and_conv(&input).unwrap();
    std::fs::write("res/impulse.pcm", audio::float32_to_pcm16le(&out_impulse))?;
    std::fs::write("res/final.pcm", audio::float32_to_pcm16le(&final_out))?;
    Ok(())
}
