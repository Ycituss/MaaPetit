//! Offline synthetic ledger replay. The main thread owns all Win32 objects.
#[path = "island/ledger.rs"]
mod ledger;
#[cfg(windows)]
#[path = "island/window.rs"]
mod window;

use std::io::{self, BufRead};
const RUN: &str = "island-replay";

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = std::env::current_dir()?;
    if !root.join(".island-replay").is_file() {
        return Err("use scripts/island_baseline.py".into());
    }
    let paint = match std::env::args().nth(1).as_deref() {
        Some("--ledger-only") => false,
        #[cfg(windows)]
        Some("--rust-window") | None => true,
        _ => return Err("expected --ledger-only or Windows --rust-window".into()),
    };
    obsyc_storage::set_runtime_dirs(Some(root.clone()), Some(root));
    let _run = obsyc_account::track_fishing_run(RUN);
    let mut driver = ledger::Driver::new();
    #[cfg(windows)]
    let mut surface = window::Surface::default();

    // Keep the window responsive while the benchmark driver sleeps or samples.
    let (tx, rx) = std::sync::mpsc::sync_channel(32);
    #[cfg(windows)]
    let owner = paint.then(window::owner);
    std::thread::spawn(move || {
        for line in io::stdin().lock().lines() {
            if tx.send(line).is_err() {
                break;
            }
            #[cfg(windows)]
            if let Some(id) = owner {
                window::wake(id);
            }
        }
        drop(tx);
        #[cfg(windows)]
        if let Some(id) = owner {
            window::wake(id);
        }
    });
    println!("host-ready");
    loop {
        let line = if paint {
            #[cfg(windows)]
            window::pump();
            match rx.try_recv() {
                Ok(line) => line?,
                Err(std::sync::mpsc::TryRecvError::Empty) => {
                    #[cfg(windows)]
                    window::wait()?;
                    continue;
                }
                Err(_) => break,
            }
        } else if let Ok(line) = rx.recv() {
            line?
        } else {
            break;
        };
        match line.as_str() {
            "quit" => break,
            "check" => {
                #[cfg_attr(not(windows), allow(unused_mut))]
                let mut report = driver.report();
                #[cfg(windows)]
                if paint {
                    report["nativePaint"] = surface.visible().into();
                    report["draws"] = surface.draws.into();
                }
                println!("{report}");
            }
            _ => {
                driver.apply(&line)?;
                #[cfg(windows)]
                if paint {
                    if line == "close" {
                        surface.close();
                    } else {
                        surface.update(driver.visible, driver.active(), driver.snapshot)?;
                    }
                }
                if matches!(line.as_str(), "open" | "hide" | "show" | "close" | "stop") {
                    println!("ok");
                }
            }
        }
    }
    Ok(())
}
