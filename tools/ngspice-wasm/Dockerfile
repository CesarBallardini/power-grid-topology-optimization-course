# Compiles ngspice as a shared library (--with-ngshared) to WebAssembly and
# produces an ES6 module (ngspice.js + ngspice.wasm) for use from a Web
# Worker or from Node.
#
# Usage (build.sh does it):
#   docker build --target artifacts --output type=local,dest=<folder> tools/ngspice-wasm
#
# Pinned versions: raise them on purpose, together with NGSPICE_SHA256, and
# check that the patches in patches/ still apply.

# emsdk 7.0.3 (emcc 7.0.3, node 24). The digest pins the exact image.
ARG EMSDK_IMAGE=emscripten/emsdk:7.0.3@sha256:703408bd4840c3e2be1a774b7887bd2f70371e4be59c797a3de04e5e09144a11

FROM ${EMSDK_IMAGE} AS build

# ngspice 47, the latest stable release published on SourceForge. The sha256
# is the one SourceForge publishes for that file (and the one computed when it
# was downloaded).
ARG NGSPICE_VERSION=47
ARG NGSPICE_SHA256=894e649651f1838a14095e5a5439e7d3aa63e87ede14d283173fda4fcdef675f

WORKDIR /src
RUN curl -fsSL -o ngspice.tar.gz \
        "https://downloads.sourceforge.net/project/ngspice/ng-spice-rework/${NGSPICE_VERSION}/ngspice-${NGSPICE_VERSION}.tar.gz" \
 && echo "${NGSPICE_SHA256}  ngspice.tar.gz" | sha256sum -c - \
 && tar xzf ngspice.tar.gz \
 && rm ngspice.tar.gz \
 && mv "ngspice-${NGSPICE_VERSION}" ngspice

# Patches: every patches/*.patch is applied in alphabetical order, with -p1
# from the root of the ngspice tree. A patch that does not apply (or applies
# with rejects) fails the build. The *.patch.example files are not applied.
COPY patches/ /src/patches/
RUN set -eu; cd /src/ngspice; \
    for p in $(find /src/patches -maxdepth 1 -type f -name '*.patch' | sort); do \
        echo "Applying $(basename "$p")"; \
        patch -p1 --forward --batch --no-backup-if-mismatch < "$p"; \
    done

# Configuration for cross-compilation:
# - --host=wasm32-unknown-emscripten: ngspice-47's config.sub already knows
#   emscripten. With that host, libtool decides it cannot build shared
#   libraries (build_libtool_libs=no) and produces only libngspice.a.
# - --disable-xspice and --disable-osdi: XSPICE code models (.cm) and OSDI
#   models (.osdi) are loaded with dlopen(), which does not exist in a
#   standalone WebAssembly module; XSPICE also needs to compile and run cmpp
#   on the host.
# - --with-readline=no and --with-fftw3=no: those libraries do not exist for
#   wasm (and readline is not used in shared-library mode).
# - CIDER stays disabled (the default).
# - --prefix=/ngspice: ngspice looks for its spinit in
#   /ngspice/share/ngspice/scripts/spinit, the path where it is embedded below.
# - No -pthread: configure finds emscripten's pthread stubs
#   (HAVE_LIBPTHREAD), but pthread_create is never called because the worker
#   uses the synchronous "run" command, not "bg_run".
WORKDIR /src/ngspice/build
RUN emconfigure ../configure \
        --host=wasm32-unknown-emscripten \
        --build=x86_64-pc-linux-gnu \
        --prefix=/ngspice \
        --with-ngshared \
        --disable-debug \
        --without-x \
        --disable-openmp \
        --disable-xspice \
        --disable-osdi \
        --with-readline=no \
        --with-fftw3=no \
        CFLAGS="-O2" CXXFLAGS="-O2"

# Compilation. With --with-ngshared, configure sets STATIC=-shared and
# src/Makefile.am sets libngspice_la_CFLAGS/LDFLAGS=-shared; libtool answers
# "cannot build a shared library" for each object. Emptying those variables
# on the make command line (which takes precedence over the Makefile)
# produces ordinary objects and a single static archive src/.libs/libngspice.a
# with every convenience library inside. The .so that libtool would produce
# is of no use in emscripten: the final link is done by hand with em++.
RUN emmake make -j"$(nproc)" STATIC= libngspice_la_CFLAGS= libngspice_la_LDFLAGS= \
 && ls -l src/.libs/libngspice.a

# Minimal spinit, embedded in MEMFS (see the comment in the file itself).
COPY spinit /src/spinit

# Final link:
# - em++, not emcc: the HICUM L2 model is written in C++ and needs libc++
#   (operator new/delete and __cxa_throw). C++ exceptions stay in
#   emscripten's default mode (an exception aborts the module); the worker
#   detects the abort and creates the engine again.
# - setjmp/longjmp: ngspice uses them to return from fatal errors
#   (shared_exit -> longjmp to ngSpice_Command/ngSpice_Circ). Emscripten's
#   default support is enough, as long as compilation and linking use the
#   same mode (they do: neither passes -fwasm-exceptions).
# - STACK_SIZE: the default stack (64 KB) is too small for ngspice's netlist
#   parser; 4 MB leaves room for nested subcircuits.
# - The exported functions are forced from the static archive: the linker
#   only takes the objects reachable from them.
RUN mkdir -p /out \
 && em++ -O2 src/.libs/libngspice.a -o /out/ngspice.js \
        -sMODULARIZE=1 \
        -sEXPORT_ES6=1 \
        -sALLOW_MEMORY_GROWTH=1 \
        -sALLOW_TABLE_GROWTH=1 \
        -sEXPORT_NAME=createNgspice \
        -sENVIRONMENT=web,worker,node \
        -sSTACK_SIZE=4MB \
        -sINITIAL_MEMORY=32MB \
        -sEXPORTED_FUNCTIONS=_ngSpice_Init,_ngSpice_Command,_ngSpice_Circ,_ngGet_Vec_Info,_ngSpice_AllVecs,_ngSpice_CurPlot,_ngSpice_AllPlots,_malloc,_free \
        -sEXPORTED_RUNTIME_METHODS=addFunction,removeFunction,stringToUTF8,UTF8ToString,lengthBytesUTF8,HEAP8,HEAPU8,HEAP16,HEAP32,HEAPU32,HEAPF64,FS \
        --embed-file /src/spinit@/ngspice/share/ngspice/scripts/spinit \
        -lm \
 && ls -l /out

# Minimal final stage: only the two files, to export them with
# "docker build --output type=local,dest=...".
FROM scratch AS artifacts
COPY --from=build /out/ngspice.js /out/ngspice.wasm /
