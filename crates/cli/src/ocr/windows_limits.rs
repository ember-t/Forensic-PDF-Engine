//! Optional hard limits, installed before loading any ONNX sessions.
use super::Options;
use anyhow::{ensure, Context, Result};
use std::io;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::ptr;
use windows_sys::Win32::System::{JobObjects::*, Threading::GetCurrentProcess};

pub(super) fn apply(options: &Options) -> Result<Option<OwnedHandle>> {
    if options.cpu_percent.is_none() && options.commit_limit_mib.is_none() {
        return Ok(None);
    }
    // SAFETY: create an unnamed job with default security. The returned handle
    // is uniquely owned and closed by OwnedHandle on failure or process exit.
    let handle = unsafe { CreateJobObjectW(ptr::null(), ptr::null()) };
    if handle.is_null() {
        return Err(io::Error::last_os_error()).context("create Windows job");
    }
    let job = unsafe { OwnedHandle::from_raw_handle(handle) };

    if let Some(percent) = options.cpu_percent {
        let cpu = JOBOBJECT_CPU_RATE_CONTROL_INFORMATION {
            ControlFlags: JOB_OBJECT_CPU_RATE_CONTROL_ENABLE | JOB_OBJECT_CPU_RATE_CONTROL_HARD_CAP,
            Anonymous: JOBOBJECT_CPU_RATE_CONTROL_INFORMATION_0 {
                CpuRate: percent * 100,
            },
        };
        // SAFETY: the pointer and size match the information class for this call.
        let ok = unsafe {
            SetInformationJobObject(
                job.as_raw_handle(),
                JobObjectCpuRateControlInformation,
                ptr::from_ref(&cpu).cast(),
                size_of_val(&cpu) as u32,
            )
        };
        if ok == 0 {
            return Err(io::Error::last_os_error()).context("set CPU rate cap");
        }
    }
    if let Some(mib) = options.commit_limit_mib {
        let minimum = options.jobs * (options.max_mib + if options.tiny { 320 } else { 448 });
        ensure!(mib >= minimum, "commit limit too low for requested concurrency and file limit, allow at least {minimum} MiB");
        let mut limits = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_PROCESS_MEMORY;
        // Job membership is inherited by the OCR children. CPU is shared,
        // but each process (including the small supervisor) has its own limit.
        let per_process = if options.isolate {
            mib / options.jobs
        } else {
            mib
        };
        limits.ProcessMemoryLimit = (per_process as usize)
            .checked_mul(1024 * 1024)
            .context("commit limit overflow")?;
        // SAFETY: initialized job limit structure, borrowed for this synchronous call.
        let ok = unsafe {
            SetInformationJobObject(
                job.as_raw_handle(),
                JobObjectExtendedLimitInformation,
                ptr::from_ref(&limits).cast(),
                size_of_val(&limits) as u32,
            )
        };
        if ok == 0 {
            return Err(io::Error::last_os_error()).context("set process commit limit");
        }
    }
    // SAFETY: only the current process is attached. No other processes are modified.
    if unsafe { AssignProcessToJobObject(job.as_raw_handle(), GetCurrentProcess()) } == 0 {
        return Err(io::Error::last_os_error()).context("apply Windows job limits");
    }
    Ok(Some(job))
}
