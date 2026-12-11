//! Stamps the git commit into the binary (as `SOBER_COMMIT`), so files the
//! engine writes, such as `datagen`'s notes, can say which code made them.
//! "unknown" when git isn't there (a source archive, for example); a build
//! never fails because of it.

use std::process::Command;

fn main() {
    let git = |args: &[&str]| -> Option<String> {
        let out = Command::new("git").args(args).output().ok()?;
        out.status
            .success()
            .then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
    };
    let commit = match git(&["rev-parse", "--short", "HEAD"]) {
        Some(hash) => {
            // "+changes" when the working tree differs from that commit.
            let dirty = git(&["status", "--porcelain", "--untracked-files=no"])
                .is_some_and(|s| !s.is_empty());
            if dirty {
                format!("{hash}+changes")
            } else {
                hash
            }
        }
        None => "unknown".to_string(),
    };
    println!("cargo:rustc-env=SOBER_COMMIT={commit}");
    // Rebuild when the checked-out commit or the index changes.
    for path in [".git/HEAD", ".git/index"] {
        println!("cargo:rerun-if-changed={path}");
    }
}
