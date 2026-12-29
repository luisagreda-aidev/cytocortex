//! Deterministic numerical parity CLI for verifying Rust <-> PyTorch equivalence across all 6 cells.
use cytocortex_rs::{
    AstrocyteBank, Complex, calibron_aggregate, dcaap, metaplastic_shunt_delta_step,
    neural_alu_scalar, oscillon_step, shunt_delta_step, sparsemax,
};

fn main() {
    // 1. Cell 1: dCaAP
    let dcaap_in = [-2.5_f64, -1.0, 0.0, 0.75, 1.5, 3.0];
    let dcaap_out: Vec<f64> = dcaap_in.iter().map(|&z| dcaap(z, 0.25)).collect();

    // 2. Cell 2: Shunt-Gate + Gated DeltaNet step (1 write + 5 vetoed filler steps)
    let dh = 4usize;
    let mut s = vec![0.0_f64; dh * dh];
    let k0 = [1.0, 0.0, 0.0, 0.0];
    let v0 = [0.25, -0.5, 0.75, -0.25];
    let (o_write, m_write, eps_write) =
        shunt_delta_step(&mut s, dh, &k0, &k0, &v0, 0.92, 1.0, 4.0, 0.6, 0.35, 0.5, true);
    let kf = [0.0, 1.0, 0.0, 0.0];
    let vf = [0.9, 0.9, 0.9, 0.9];
    let mut m_filler = 1.0;
    let mut o_after = vec![0.0; dh];
    for _ in 0..5 {
        let (o, m, _) =
            shunt_delta_step(&mut s, dh, &k0, &kf, &vf, 0.85, 1.0, -4.0, 0.1, 1.0, 0.5, true);
        m_filler = m;
        o_after = o;
    }

    // 3. Cell 3: Oscillon unit step (alpha=1, eta=0 pure rotation + bind/unbind)
    let mut z = vec![Complex { re: 0.6, im: -0.8 }, Complex { re: 0.0, im: 1.0 }];
    let omega = [std::f64::consts::PI, 0.4 * std::f64::consts::PI];
    let alpha = [1.0, 1.0];
    let eta = [0.0, 0.0];
    let kp = [0.5, -0.3];
    let v = [Complex { re: 0.3, im: -0.4 }, Complex { re: -0.5, im: 0.2 }];
    let qp = [0.25, -0.75];
    let osc_out = oscillon_step(&mut z, &omega, &alpha, &eta, &kp, &v, &qp);

    // 4. Cell 4: Astrocyte 0-BP local delta update
    let w_base = vec![0.1, -0.2, 0.3, 0.0, -0.1, 0.2, 0.0, 0.4];
    let bank = AstrocyteBank::new(4, 2, w_base);
    let xs = vec![vec![1.0, 0.0, 0.5, 0.0], vec![0.0, 1.0, 0.0, -0.5]];
    let ys = vec![vec![1.5, -0.5], vec![-0.8, 1.2]];
    let dw = bank.adapt_0bp(&xs, &ys, 0.05, 0.9, 3);

    // 5. Cell 5: Calibron aggregate
    let branches = vec![
        vec![1.0, -0.5, 0.2],
        vec![0.5, 0.5, -0.2],
        vec![1.5, -1.0, 0.6],
        vec![0.0, 0.0, 0.4],
    ];
    let (cal_mu, cal_u, cal_steps) = calibron_aggregate(&branches, 0.08, 6);

    // 6. Cell 6: Sparsemax + Neural ALU
    let sp_in = [3.2_f64, 2.8, 0.1, -1.5, -4.0, 0.0];
    let sp_out = sparsemax(&sp_in);
    let alu_mul = neural_alu_scalar(&[-42.5, 18.0], &[0.0, 0.0], &[1.0, 1.0], 0.0);
    let alu_add = neural_alu_scalar(&[-42.5, 18.0], &[1.0, -1.0], &[0.0, 0.0], 1.0);

    // 7. v1.1 Metaplastic O(1) key-occupancy Shunt-Gate step (write + protected repeat key)
    let mut sm = vec![0.0_f64; dh * dh];
    let mut k_occ = vec![0.0_f64; dh * dh];
    let mut occ_tot = 0.0_f64;
    let vp0 = [0.0_f64; 4];
    let (meta_o1, meta_m1, meta_occ1) = metaplastic_shunt_delta_step(
        &mut sm, &mut k_occ, &mut occ_tot, dh,
        &k0, &k0, &v0, &vp0, 0.92, 1.0, 0.6, 0.6, 3.0, 0.2, 0.25, 0.5,
    );
    let (meta_o2, meta_m2, meta_occ2) = metaplastic_shunt_delta_step(
        &mut sm, &mut k_occ, &mut occ_tot, dh,
        &k0, &k0, &vf, &vp0, 0.92, 1.0, 0.6, 0.6, 3.0, 0.2, 0.25, 0.5,
    );

    // Print valid JSON
    println!("{{");
    println!("  \"dcaap\": {:?},", dcaap_out);
    println!("  \"shunt_o_write\": {:?},", o_write);
    println!("  \"shunt_m_write\": {:.15},", m_write);
    println!("  \"shunt_eps_write\": {:.15},", eps_write);
    println!("  \"shunt_m_filler\": {:.15},", m_filler);
    println!("  \"shunt_o_after\": {:?},", o_after);
    println!(
        "  \"osc_out\": [{:.15}, {:.15}, {:.15}, {:.15}],",
        osc_out[0].re, osc_out[0].im, osc_out[1].re, osc_out[1].im
    );
    println!("  \"astro_dw\": {:?},", dw);
    println!("  \"cal_mu\": {:?},", cal_mu);
    println!("  \"cal_u\": {:.15},", cal_u);
    println!("  \"cal_steps\": {},", cal_steps);
    println!("  \"sparsemax\": {:?},", sp_out);
    println!("  \"alu_mul\": {:.15},", alu_mul);
    println!("  \"alu_add\": {:.15},", alu_add);
    println!("  \"meta_o1\": {:?},", meta_o1);
    println!("  \"meta_m1\": {:.15},", meta_m1);
    println!("  \"meta_occ1\": {:.15},", meta_occ1);
    println!("  \"meta_o2\": {:?},", meta_o2);
    println!("  \"meta_m2\": {:.15},", meta_m2);
    println!("  \"meta_occ2\": {:.15}", meta_occ2);
    println!("}}");
}
