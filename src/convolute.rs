fn convolute(a: Vec<f32>, b: Vec<f32>) -> Vec<f32> {
    let mut out = vec![];
    for i in 0..a.len() {
        let mut sum = 0.0_f32;
        for j in 0..b.len() {
            sum += b.get(i + j).unwrap_or(&0.0_f32);
        }
        out.push(sum);
    }
    out
}
