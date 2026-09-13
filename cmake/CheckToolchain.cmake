# NInfer-2070 CUDA / host toolchain preflight (sm_75 hard requirement).

function(ninfer_check_toolchain)
  set(NINFER_TOOLCHAIN_OK TRUE)
  set(NINFER_TOOLCHAIN_ISSUES "")

  # Prefer an explicit CUDA toolkit root if provided.
  if(DEFINED ENV{CUDA_HOME} AND EXISTS "$ENV{CUDA_HOME}/bin/nvcc")
    set(CUDAToolkit_ROOT "$ENV{CUDA_HOME}" CACHE PATH "CUDA toolkit root" FORCE)
  elseif(EXISTS "/home/kirua/app/deps/usr/local/cuda-13.1/bin/nvcc")
    set(CUDAToolkit_ROOT "/home/kirua/app/deps/usr/local/cuda-13.1" CACHE PATH "CUDA toolkit root" FORCE)
  endif()

  find_program(NINFER_NVCC nvcc
    HINTS
      "${CUDAToolkit_ROOT}/bin"
      "/home/kirua/app/deps/usr/local/cuda-13.1/bin"
      "/usr/local/cuda/bin"
    NO_DEFAULT_PATH
  )
  if(NOT NINFER_NVCC)
    find_program(NINFER_NVCC nvcc)
  endif()

  if(NOT NINFER_NVCC)
    set(NINFER_TOOLCHAIN_OK FALSE)
    string(APPEND NINFER_TOOLCHAIN_ISSUES
      "Missing real nvcc binary. Checked CUDAToolkit_ROOT='${CUDAToolkit_ROOT}'. "
      "A CUDA runtime tree without a compiler is not sufficient.\n")
  else()
    execute_process(
      COMMAND "${NINFER_NVCC}" --version
      OUTPUT_VARIABLE _nvcc_ver
      ERROR_VARIABLE _nvcc_err
      RESULT_VARIABLE _nvcc_rc
      OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    if(NOT _nvcc_rc EQUAL 0)
      set(NINFER_TOOLCHAIN_OK FALSE)
      string(APPEND NINFER_TOOLCHAIN_ISSUES "nvcc at ${NINFER_NVCC} failed (--version rc=${_nvcc_rc}): ${_nvcc_err}\n")
    else()
      message(STATUS "NInfer nvcc: ${NINFER_NVCC}")
      message(STATUS "NInfer nvcc version:\n${_nvcc_ver}")
    endif()
  endif()

  find_program(NINFER_NVIDIA_SMI nvidia-smi)
  if(NOT NINFER_NVIDIA_SMI)
    set(NINFER_TOOLCHAIN_OK FALSE)
    string(APPEND NINFER_TOOLCHAIN_ISSUES "nvidia-smi not found; cannot verify driver/GPU.\n")
  else()
    execute_process(
      COMMAND "${NINFER_NVIDIA_SMI}" --query-gpu=name,compute_cap,driver_version,memory.total,memory.free
                       --format=csv,noheader
      OUTPUT_VARIABLE _smi_out
      ERROR_VARIABLE _smi_err
      RESULT_VARIABLE _smi_rc
      OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    if(NOT _smi_rc EQUAL 0)
      set(NINFER_TOOLCHAIN_OK FALSE)
      string(APPEND NINFER_TOOLCHAIN_ISSUES "nvidia-smi query failed: ${_smi_err}\n")
    else()
      message(STATUS "NInfer GPU: ${_smi_out}")
      # compute_cap may appear as 7.5
      if(NOT _smi_out MATCHES "7\\.5")
        # Fall back: accept RTX 2070 by name even if format differs.
        if(NOT _smi_out MATCHES "2070")
          set(NINFER_TOOLCHAIN_OK FALSE)
          string(APPEND NINFER_TOOLCHAIN_ISSUES
            "Expected compute capability 7.5 (Turing / RTX 2070). Got: ${_smi_out}\n")
        endif()
      endif()
    endif()
  endif()

  if(NOT NINFER_TOOLCHAIN_OK)
    message(WARNING
      "NInfer-2070 toolchain preflight FAILED:\n${NINFER_TOOLCHAIN_ISSUES}"
      "CUDA sources will be skipped unless NINFER_FORCE_CUDA=ON.")
    set(NINFER_CUDA_AVAILABLE FALSE CACHE INTERNAL "CUDA preflight ok" FORCE)
    set(NINFER_CUDA_AVAILABLE FALSE PARENT_SCOPE)
  else()
    set(NINFER_CUDA_AVAILABLE TRUE CACHE INTERNAL "CUDA preflight ok" FORCE)
    set(NINFER_CUDA_AVAILABLE TRUE PARENT_SCOPE)
  endif()

  set(NINFER_NVCC "${NINFER_NVCC}" PARENT_SCOPE)
  set(NINFER_TOOLCHAIN_ISSUES "${NINFER_TOOLCHAIN_ISSUES}" PARENT_SCOPE)
endfunction()
