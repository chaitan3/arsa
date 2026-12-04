use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let out = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let src = PathBuf::from("shaders/bgra_to_nv12.comp");
    let dst = out.join("bgra_to_nv12.spv");
    let glslang = env::var("GLSLANG_VALIDATOR").unwrap_or_else(|_| {
        for p in ["glslangValidator", "/usr/sbin/glslangValidator", "/usr/bin/glslangValidator"] {
            if Command::new(p).arg("--version").output().is_ok() {
                return p.to_string();
            }
        }
        panic!("glslangValidator not found; install glslang-tools (or set GLSLANG_VALIDATOR)");
    });
    let output = Command::new(glslang)
        .args(["-V", "--target-env", "vulkan1.1", "-S", "comp", "-o"])
        .arg(&dst)
        .arg(&src)
        .output()
        .unwrap_or_else(|e| panic!("run glslangValidator: {e}"));
    if !output.status.success() {
        panic!(
            "glslangValidator failed:\n{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
    println!("cargo:rerun-if-changed=shaders/bgra_to_nv12.comp");
    println!("cargo:rerun-if-env-changed=GLSLANG_VALIDATOR");
}
