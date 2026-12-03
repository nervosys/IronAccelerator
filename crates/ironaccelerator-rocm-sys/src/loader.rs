//! Dynamic library loader. Identical contract to the CUDA sys crate.

use libloading::Library;
use std::path::{Path, PathBuf};

pub type LoaderResult<T> = Result<T, LoadError>;

#[derive(Debug)]
pub enum LoadError {
    LibraryNotFound {
        tried: Vec<String>,
        last: String,
    },
    SymbolMissing {
        lib: &'static str,
        symbol: &'static str,
        err: String,
    },
}

impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::LibraryNotFound { tried, last } => {
                write!(f, "could not load any of {tried:?}: last error = {last}")
            }
            Self::SymbolMissing { lib, symbol, err } => {
                write!(f, "{lib}: missing symbol `{symbol}`: {err}")
            }
        }
    }
}

impl std::error::Error for LoadError {}

/// Opens `candidates` in this order, returning the first that loads:
///
/// 1. each name in `IRON_ROCM_LIBDIR`, if set;
/// 2. each name in the HIP SDK / ROCm install directories named by
///    `HIP_PATH` and `ROCM_PATH` (`bin/`, `lib/`), which their installers
///    record but do not always add to the loader path;
/// 3. the newest version-stamped file in those directories matching a
///    version-stamped candidate (`hiprtc0605.dll` also finds
///    `hiprtc0702.dll`, `amdhip64_6.dll` finds `amdhip64_7.dll`), so a newer
///    SDK than the names listed still loads;
/// 4. each name through the system loader search (`PATH` /
///    `LD_LIBRARY_PATH` / `ld.so.cache`; on Windows also `System32`, where
///    the AMD display driver installs `amdhip64_*.dll`).
///
/// A configured install comes before the system search so every ROCm
/// library, the HIP runtime included, is taken from the same install. The
/// HIP SDK's hipBLAS, rocBLAS and MIOpen link against the SDK's own
/// `amdhip64_*.dll`; with the display driver's (older) runtime loaded
/// instead, the process holds two HIP runtimes, and a stream or device
/// pointer from one crashes the other.
pub fn try_load(candidates: &[&str]) -> LoaderResult<Library> {
    let explicit = env_dir("IRON_ROCM_LIBDIR");
    let sdk = sdk_dirs();
    let mut tried: Vec<String> = Vec::new();
    let mut last_err = String::new();

    if let Some(dir) = &explicit {
        for name in candidates {
            if let Some(lib) = try_path(dir.join(name), &mut tried, &mut last_err) {
                return Ok(lib);
            }
        }
    }
    for dir in &sdk {
        for name in candidates {
            let path = dir.join(name);
            if path.is_file() {
                if let Some(lib) = try_path(path, &mut tried, &mut last_err) {
                    return Ok(lib);
                }
            }
        }
    }
    for dir in explicit.iter().chain(sdk.iter()) {
        for name in candidates {
            if let Some(path) = newest_versioned(dir, name) {
                if let Some(lib) = try_path(path, &mut tried, &mut last_err) {
                    return Ok(lib);
                }
            }
        }
    }
    for name in candidates {
        tried.push((*name).to_string());
        match unsafe { Library::new(*name) } {
            Ok(lib) => return Ok(lib),
            Err(e) => last_err = format!("{name}: {e}"),
        }
    }
    Err(LoadError::LibraryNotFound {
        tried,
        last: last_err,
    })
}

fn try_path(path: PathBuf, tried: &mut Vec<String>, last_err: &mut String) -> Option<Library> {
    tried.push(path.display().to_string());
    match open_path(&path) {
        Ok(lib) => Some(lib),
        Err(e) => {
            *last_err = format!("{}: {e}", path.display());
            None
        }
    }
}

fn env_dir(var: &str) -> Option<PathBuf> {
    std::env::var_os(var)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

/// `bin/` and `lib/` under `HIP_PATH` and `ROCM_PATH`, existing ones only.
fn sdk_dirs() -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    for var in ["HIP_PATH", "ROCM_PATH"] {
        if let Some(root) = env_dir(var) {
            for sub in ["bin", "lib"] {
                let d = root.join(sub);
                if d.is_dir() && !dirs.contains(&d) {
                    dirs.push(d);
                }
            }
        }
    }
    dirs
}

/// Opens a library by full path. On Windows, dependencies are then also
/// resolved from the library's own directory (`LOAD_WITH_ALTERED_SEARCH_PATH`)
/// — HIPRTC, for one, loads `hiprtc-builtins*.dll` and `amd_comgr*.dll` from
/// beside itself, which the default search would not find.
fn open_path(path: &Path) -> Result<Library, libloading::Error> {
    #[cfg(windows)]
    unsafe {
        use libloading::os::windows::{Library as WinLibrary, LOAD_WITH_ALTERED_SEARCH_PATH};
        WinLibrary::load_with_flags(path, LOAD_WITH_ALTERED_SEARCH_PATH).map(Library::from)
    }
    #[cfg(not(windows))]
    unsafe {
        Library::new(path)
    }
}

/// Splits a version-stamped library name into its stem. A stamp is
/// `_<digits>` or HIP's four-digit `MMmm` form: `hiprtc0605.dll` →
/// `("hiprtc", ".dll")`, `amdhip64_6.dll` → `("amdhip64", ".dll")`, but
/// `amdhip64.dll` → `None` (the `64` is part of the name);
/// `libhiprtc.so.6` → `None` (Unix sonames are resolved by the system
/// loader). Names without a version stamp (`hipblas.dll`) give `None`.
fn version_stem(name: &str) -> Option<(&str, &str)> {
    let (base, ext) = match name.rfind('.') {
        Some(i) if name[i..].eq_ignore_ascii_case(".dll") => (&name[..i], &name[i..]),
        _ => return None,
    };
    let stem = base.trim_end_matches(|c: char| c.is_ascii_digit());
    let digits = base.len() - stem.len();
    let stem = match stem.strip_suffix('_') {
        Some(s) if digits > 0 => s,
        _ if digits >= 4 => stem,
        _ => return None,
    };
    (!stem.is_empty()).then_some((stem, ext))
}

/// The file in `dir` named `<stem>_<digits><ext>` or `<stem><4+ digits><ext>`
/// for `candidate`'s stem
/// with the greatest version stamp, if `candidate` is version-stamped.
/// `hiprtc-builtins0607.dll` does not match the `hiprtc` stem.
fn newest_versioned(dir: &Path, candidate: &str) -> Option<PathBuf> {
    let (stem, ext) = version_stem(candidate)?;
    let mut best: Option<(u64, PathBuf)> = None;
    for entry in std::fs::read_dir(dir).ok()?.flatten() {
        let file = entry.file_name();
        let Some(file) = file.to_str() else { continue };
        if file.len() <= stem.len() + ext.len()
            || !file[..stem.len()].eq_ignore_ascii_case(stem)
            || !file[file.len() - ext.len()..].eq_ignore_ascii_case(ext)
        {
            continue;
        }
        let mid = &file[stem.len()..file.len() - ext.len()];
        let (underscored, digits) = match mid.strip_prefix('_') {
            Some(d) => (true, d),
            None => (false, mid),
        };
        if digits.is_empty()
            || !digits.bytes().all(|b| b.is_ascii_digit())
            || (!underscored && digits.len() < 4)
        {
            continue;
        }
        let Ok(v) = digits.parse::<u64>() else {
            continue;
        };
        if best.as_ref().is_none_or(|(bv, _)| v > *bv) {
            best = Some((v, entry.path()));
        }
    }
    best.map(|(_, p)| p)
}

/// # Safety
/// Caller asserts the symbol has the declared signature.
pub unsafe fn sym<T: Copy>(
    lib: &Library,
    library_name: &'static str,
    symbol: &'static str,
) -> LoaderResult<T> {
    let mut c = Vec::with_capacity(symbol.len() + 1);
    c.extend_from_slice(symbol.as_bytes());
    c.push(0);
    unsafe {
        let r: Result<libloading::Symbol<T>, _> = lib.get(&c[..]);
        match r {
            Ok(s) => Ok(*s),
            Err(e) => Err(LoadError::SymbolMissing {
                lib: library_name,
                symbol,
                err: format!("{e}"),
            }),
        }
    }
}

/// # Safety
/// Same as [`sym`].
pub unsafe fn sym_opt<T: Copy>(lib: &Library, symbol: &'static str) -> Option<T> {
    let mut c = Vec::with_capacity(symbol.len() + 1);
    c.extend_from_slice(symbol.as_bytes());
    c.push(0);
    unsafe {
        let r: Result<libloading::Symbol<T>, _> = lib.get(&c[..]);
        r.ok().map(|s| *s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_stems() {
        assert_eq!(version_stem("hiprtc0605.dll"), Some(("hiprtc", ".dll")));
        assert_eq!(version_stem("amdhip64_6.dll"), Some(("amdhip64", ".dll")));
        assert_eq!(version_stem("hipblas.dll"), None);
        assert_eq!(version_stem("amdhip64.dll"), None);
        assert_eq!(version_stem("libhiprtc.so.6"), None);
        assert_eq!(version_stem("libamdhip64.so"), None);
    }

    #[test]
    fn newest_versioned_picks_highest_stamp_and_skips_lookalikes() {
        let dir = std::env::temp_dir().join(format!("iron-rocm-loader-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for f in [
            "hiprtc0604.dll",
            "hiprtc0607.dll",
            "hiprtc-builtins0609.dll",
            "hiprtc.dll",
            "amdhip64_6.dll",
            "amdhip64_7.dll",
            "amdhip64.dll",
            "notes.txt",
        ] {
            std::fs::write(dir.join(f), b"").unwrap();
        }
        let name =
            |p: Option<PathBuf>| p.map(|p| p.file_name().unwrap().to_string_lossy().into_owned());
        assert_eq!(
            name(newest_versioned(&dir, "hiprtc0605.dll")).as_deref(),
            Some("hiprtc0607.dll")
        );
        assert_eq!(
            name(newest_versioned(&dir, "amdhip64_6.dll")).as_deref(),
            Some("amdhip64_7.dll")
        );
        assert_eq!(newest_versioned(&dir, "hipblas.dll"), None);
        assert_eq!(newest_versioned(&dir, "amdhip64.dll"), None);
        assert_eq!(newest_versioned(&dir, "MIOpen0601.dll"), None);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
