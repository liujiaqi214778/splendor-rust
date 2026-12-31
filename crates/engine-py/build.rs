fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    // Allow `cargo build/test --workspace` on macOS to link the PyO3 cdylib directly
    // (maturin passes these flags automatically; Python resolves symbols at dlopen time).
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        println!("cargo:rustc-cdylib-link-arg=-undefined");
        println!("cargo:rustc-cdylib-link-arg=dynamic_lookup");
    }
}
