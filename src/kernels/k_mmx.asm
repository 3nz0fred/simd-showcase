; Tier: MMX (1997) - 64-bit integer SIMD, hand-written in MASM because MSVC has
; no MMX intrinsics on x64.
;
; Fixed-point Mandelbrot: z is stored as four signed Q3.12 words
;   [zr0, zi0, zr1, zi1]   (two pixels per MMX register)
; and PMADDWD (multiply 4 words, add adjacent pairs into 2 dwords) does the
; heavy lifting in classic MMX style:
;   pmaddwd(Z, Z)                  -> zr^2 + zi^2   (escape test)
;   pmaddwd(Z, [zr,-zi,zr,-zi])    -> zr^2 - zi^2   (new real part)
;   pmaddwd(Z, [zi, zr, zi, zr])   -> 2*zr*zi       (new imaginary part)
; Products are Q.24 dwords; c is supplied in Q.24 and the result is shifted
; back to Q.12 and re-packed with saturation (PACKSSDW).
;
; Q3.12 only resolves 1/4096, so the image turns blocky as soon as you zoom:
; that is the point - it shows why the industry moved to floating point SIMD.

.const
ALIGN 8
conj_w  dw 1, -1, 1, -1
four24  dd 04000000h, 04000000h          ; 4.0 in Q.24

.code
; void mmx_mandel_pair(MmxPair* p)        rcx = p
; struct MmxPair { int32 cr24[2]; int32 ci24[2]; int32 maxIter; int32 pad; int32 count[2]; }
mmx_mandel_pair PROC
    movq    mm1, qword ptr [rcx]          ; cr (Q.24) for both pixels
    movq    mm2, qword ptr [rcx+8]        ; ci (Q.24) for both pixels
    mov     edx, dword ptr [rcx+16]       ; maxIter
    pxor    mm0, mm0                      ; z = 0
mmx_start::                               ; Julia joins here with z = pixel
    pcmpeqd mm3, mm3                      ; active mask = all ones
    pxor    mm4, mm4                      ; counts = 0
    test    edx, edx
    jle     done

iter_loop:
    ; escape test on the current z
    movq    mm5, mm0
    pmaddwd mm5, mm0                      ; |z|^2 per pixel (Q.24)
    pcmpgtd mm5, qword ptr [four24]       ; escaped = |z|^2 > 4
    pandn   mm5, mm3                      ; still = ~escaped & active (sticky)
    movq    mm3, mm5
    psubd   mm4, mm3                      ; count += 1 where still active
    packssdw mm5, mm5
    movd    eax, mm5
    test    eax, eax
    jz      done                          ; both pixels escaped

    ; real: zr^2 - zi^2 + cr
    movq    mm5, mm0
    pmullw  mm5, qword ptr [conj_w]       ; [zr, -zi, zr, -zi]
    pmaddwd mm5, mm0
    paddd   mm5, mm1
    psrad   mm5, 12                       ; back to Q.12

    ; imag: 2*zr*zi + ci   (swap words within each dword using shifts - no PSHUFW in plain MMX)
    movq    mm6, mm0
    movq    mm7, mm0
    psrld   mm6, 16
    pslld   mm7, 16
    por     mm6, mm7                      ; [zi, zr, zi, zr]
    pmaddwd mm6, mm0
    paddd   mm6, mm2
    psrad   mm6, 12

    ; re-interleave to [zr0, zi0, zr1, zi1] words
    movq    mm7, mm5
    punpckldq mm5, mm6                    ; [zr0', zi0'] dwords
    punpckhdq mm7, mm6                    ; [zr1', zi1'] dwords
    packssdw mm5, mm7                     ; saturate to words
    movq    mm0, mm5

    dec     edx
    jnz     iter_loop

done:
    movq    qword ptr [rcx+24], mm4
    emms                                  ; hand the FPU registers back to x87
    ret
mmx_mandel_pair ENDP

; void mmx_julia_pair(MmxPair* p): the same loop, started at z = p->z0 (+32) with c constant.
mmx_julia_pair PROC
    movq    mm1, qword ptr [rcx]
    movq    mm2, qword ptr [rcx+8]
    mov     edx, dword ptr [rcx+16]
    movq    mm0, qword ptr [rcx+32]
    jmp     mmx_start
mmx_julia_pair ENDP

END
