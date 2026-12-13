// Compiles shaders/*.{vert,frag} to SPIR-V with glslang (GLSLANG, default
// "glslang"), optimises and validates them with spirv-opt/spirv-val when those
// are on PATH. The binary embeds the result (src/gpu.rs, include_bytes!).
use std::{env, fs, path::PathBuf, process::Command};

fn run(cmd: &mut Command) {
    let status = cmd.status().unwrap_or_else(|e| panic!("{cmd:?}: {e}"));
    assert!(status.success(), "{cmd:?} failed");
}

fn have(tool: &str) -> bool {
    Command::new(tool).arg("--version").output().is_ok_and(|o| o.status.success())
}

fn main() {
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let glslang = env::var("GLSLANG").unwrap_or_else(|_| "glslang".into());
    let tools = have("spirv-opt") && have("spirv-val");
    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rerun-if-env-changed=GLSLANG");
    for entry in fs::read_dir("shaders").unwrap() {
        let path = entry.unwrap().path();
        let Some(ext) = path.extension().and_then(|e| e.to_str()) else { continue };
        if !matches!(ext, "vert" | "frag" | "comp") {
            continue;
        }
        let name = path.file_name().unwrap().to_str().unwrap();
        let spv = out.join(format!("{name}.spv"));
        run(Command::new(&glslang)
            .args(["-V", "--target-env", "vulkan1.4", "-Ishaders", "-g0", "-o"])
            .arg(&spv)
            .arg(&path));
        if tools {
            run(Command::new("spirv-opt").arg("-O").arg(&spv).arg("-o").arg(&spv));
            run(Command::new("spirv-val").arg("--target-env").arg("vulkan1.4").arg(&spv));
        }
    }
}
