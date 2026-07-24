use std::{
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::Mutex,
    thread,
    time::{Duration, Instant},
};

use tauri::{Manager, RunEvent};
use uuid::Uuid;

struct ApiProcess(Mutex<Option<Child>>);

fn executable_candidates() -> Vec<PathBuf> {
    let mut values = Vec::new();
    if let Ok(configured) = std::env::var("DUB_API_EXECUTABLE") {
        values.push(PathBuf::from(configured));
    }
    if let Ok(current) = std::env::current_exe() {
        if let Some(directory) = current.parent() {
            values.push(directory.join("dub-api"));
            values.push(directory.join("dub-api-aarch64-apple-darwin"));
            values.push(directory.join("dub-api-x86_64-apple-darwin"));
        }
    }
    values
}

fn spawn_api(
    app: &tauri::AppHandle,
    port: u16,
    token: &str,
) -> Result<Child, Box<dyn std::error::Error>> {
    let data_root = app.path().app_data_dir()?.join("projects");
    let app_data = app.path().app_data_dir()?;
    std::fs::create_dir_all(&data_root)?;
    let resource_dir = app.path().resource_dir()?;
    let resource_manifest = resource_dir.join("models/manifest.lock.json");
    let working_directory = std::env::var_os("DUB_WORKSPACE_ROOT")
        .map(PathBuf::from)
        .or_else(|| {
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .ancestors()
                .nth(3)
                .map(Path::to_path_buf)
        });
    let mut candidates = vec![resource_dir.join("dub-api-runtime/dub-api")];
    candidates.extend(executable_candidates());
    let packaged = candidates.into_iter().find(|candidate| candidate.is_file());
    let development_python = working_directory
        .as_ref()
        .into_iter()
        .flat_map(|directory| {
            [".venv-app/bin/python", ".venv/bin/python"]
                .into_iter()
                .map(|relative| directory.join(relative))
        })
        .find(|candidate| candidate.is_file())
        .unwrap_or_else(|| PathBuf::from("python3"));
    let (program, arguments): (PathBuf, Vec<&str>) = packaged
        .map(|path| (path, Vec::new()))
        .unwrap_or_else(|| (development_python, vec!["-m", "apps.api.main"]));
    let runtime_root = std::env::var_os("DUB_RUNTIME_ROOT")
        .map(PathBuf::from)
        .or_else(|| working_directory.clone())
        .unwrap_or_else(|| app_data.join("runtimes"));
    let mlx_python = runtime_root.join(".venv-mlx/bin/python");
    let vc_python = runtime_root.join(".venv-vc/bin/python");
    let moss_python = runtime_root.join(".venv-moss/bin/python");
    let evaluation_python = runtime_root.join(".venv-eval/bin/python");
    let diarization_python = runtime_root.join(".venv-diarization/bin/python");
    let comet_python = runtime_root.join(".venv-comet/bin/python");
    let translategemma_python = runtime_root.join(".venv-translategemma/bin/python");
    let model_backend = std::env::var("DUB_MODEL_BACKEND").unwrap_or_else(|_| {
        if mlx_python.is_file() && vc_python.is_file() && evaluation_python.is_file() {
            "local".into()
        } else {
            "demo".into()
        }
    });
    let mut command = Command::new(program);
    command
        .args(arguments)
        .env("DUB_API_HOST", "127.0.0.1")
        .env("DUB_API_PORT", port.to_string())
        .env("DUB_REQUIRE_API_TOKEN", "true")
        .env("DUB_API_TOKEN", token)
        .env("DUB_MODEL_BACKEND", model_backend)
        .env("DUB_OFFLINE", "true")
        .env("DUB_MLX_PYTHON", mlx_python)
        .env("DUB_VC_PYTHON", vc_python)
        .env("DUB_MOSS_PYTHON", moss_python)
        .env("DUB_EVALUATION_PYTHON", evaluation_python)
        .env("DUB_DIARIZATION_PYTHON", diarization_python)
        .env("DUB_COMET_PYTHON", comet_python)
        .env("DUB_TRANSLATEGEMMA_PYTHON", translategemma_python)
        .env("DUB_DATA_ROOT", &data_root)
        .env("DUB_DATABASE_PATH", data_root.join("dub-machine.sqlite3"))
        .env(
            "DUB_MODEL_MANIFEST",
            if resource_manifest.is_file() {
                resource_manifest
            } else {
                PathBuf::from("models/manifest.lock.json")
            },
        )
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::inherit());
    if let Some(directory) = working_directory {
        command.current_dir(directory);
    }
    Ok(command.spawn()?)
}

fn api_is_ready(port: u16, token: &str) -> bool {
    let Ok(mut stream) = TcpStream::connect(("127.0.0.1", port)) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(500)));
    let request = format!(
        "GET /api/health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {token}\r\nConnection: close\r\n\r\n"
    );
    if stream.write_all(request.as_bytes()).is_err() {
        return false;
    }
    let mut response = String::new();
    stream.read_to_string(&mut response).is_ok()
        && (response.starts_with("HTTP/1.1 200") || response.starts_with("HTTP/1.0 200"))
}

fn wait_for_api(port: u16, token: &str, child: &mut Child) -> Result<(), String> {
    let deadline = Instant::now() + Duration::from_secs(20);
    while Instant::now() < deadline {
        if let Ok(Some(status)) = child.try_wait() {
            return Err(format!("local API exited before readiness: {status}"));
        }
        if api_is_ready(port, token) {
            return Ok(());
        }
        thread::sleep(Duration::from_millis(100));
    }
    Err("local API did not become ready within 20 seconds".into())
}

fn stop_api_gracefully(child: &mut Child) {
    if matches!(child.try_wait(), Ok(Some(_))) {
        return;
    }
    #[cfg(unix)]
    unsafe {
        libc::kill(child.id() as i32, libc::SIGTERM);
    }
    #[cfg(not(unix))]
    {
        let _ = child.kill();
    }
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        if matches!(child.try_wait(), Ok(Some(_))) {
            return;
        }
        thread::sleep(Duration::from_millis(50));
    }
    let _ = child.kill();
    let _ = child.wait();
}

pub fn run() {
    let application = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .setup(|app| {
            let listener = TcpListener::bind(("127.0.0.1", 0))?;
            let port = listener.local_addr()?.port();
            drop(listener);
            let token = Uuid::new_v4().simple().to_string();
            let mut child = spawn_api(app.handle(), port, &token)?;
            if let Err(error) = wait_for_api(port, &token, &mut child) {
                stop_api_gracefully(&mut child);
                return Err(std::io::Error::other(error).into());
            }
            let Some(window) = app.get_webview_window("main") else {
                stop_api_gracefully(&mut child);
                return Err(std::io::Error::other("main window is unavailable").into());
            };
            if let Err(error) = window.eval(format!(
                "sessionStorage.setItem('dub-machine-api-base','http://127.0.0.1:{port}');\
                 sessionStorage.setItem('dub-machine-api-token','{token}');\
                 window.__DUB_API_BASE__='http://127.0.0.1:{port}';\
                 window.__DUB_API_TOKEN__='{token}';\
                 location.reload();"
            )) {
                stop_api_gracefully(&mut child);
                return Err(error.into());
            }
            if let Err(error) = window.show() {
                stop_api_gracefully(&mut child);
                return Err(error.into());
            }
            app.manage(ApiProcess(Mutex::new(Some(child))));
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("failed to build Dub Machine desktop application");

    application.run(|app_handle, event| {
        if matches!(event, RunEvent::Exit | RunEvent::ExitRequested { .. }) {
            if let Some(state) = app_handle.try_state::<ApiProcess>() {
                if let Ok(mut guard) = state.0.lock() {
                    if let Some(mut child) = guard.take() {
                        stop_api_gracefully(&mut child);
                    }
                }
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::api_is_ready;
    use std::{
        io::{Read, Write},
        net::TcpListener,
        thread,
    };

    #[test]
    fn readiness_probe_requires_authenticated_http_success() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind listener");
        let port = listener.local_addr().expect("listener address").port();
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept readiness probe");
            let mut request = [0_u8; 1024];
            let bytes = stream.read(&mut request).expect("read request");
            let request = String::from_utf8_lossy(&request[..bytes]);
            assert!(request.contains("Authorization: Bearer launch-token"));
            stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}")
                .expect("write response");
        });

        assert!(api_is_ready(port, "launch-token"));
        server.join().expect("join readiness server");
    }
}
