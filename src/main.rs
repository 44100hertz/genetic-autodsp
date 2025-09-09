mod audio;
mod audio_matrix;
mod genetic;
use crate::audio_matrix::AudioMatrix;

fn main() -> std::io::Result<()> {
    let input = audio::pcm16le_to_float32(include_bytes!("../res/contrived.raw"));
    // let input = audio::pcm16le_to_float32(include_bytes!("../res/contrived.raw"));
    let adam = AudioMatrix::new(&input);
    let out = genetic::evolve(adam, 2000, 32, 4, input.clone());
    dbg!(&out);
    let out_impulse = out.gen_impulse();
    let final_out = out.filter_and_conv(&input);
    std::fs::write("res/impulse.pcm", audio::float32_to_pcm16le(&out_impulse))?;
    std::fs::write("res/final.pcm", audio::float32_to_pcm16le(&final_out))?;
    Ok(())
}
