// Turns on the engine's `lab!` hooks (see src/search.rs and src/eval.rs).
fn main() {
    println!("cargo::rustc-check-cfg=cfg(sober_lab)");
    println!("cargo::rustc-cfg=sober_lab");
}
