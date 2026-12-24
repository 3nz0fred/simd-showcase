; Tier: 3DNow! (1998, AMD K6-2 through Phenom II). AMD's first floating point
; SIMD: two FP32 lanes packed in the 64-bit MMX registers. Hand-written MASM
; because no compiler offers 3DNow! intrinsics on x64.
;
; Register map (two pixels per register, lane 0 = pixel 0):
;   mm0 zr   mm1 zi   mm2 cr   mm3 ci   mm4 counts   mm5 active mask
;   mm6 zr^2 mm7 zi^2
; Escape test uses PFCMPGT; the counters and sticky mask use plain MMX
; integer ops (PANDN/PSUBD) on the same registers - 3DNow! and MMX share them.
; 3DNow! has no infinities or NaNs (results saturate), and the sticky mask
; keeps escaped lanes from being counted again.
;
; Only K6-2/K6-III/Athlon/Athlon 64/Phenom CPUs can run this; it is
; dispatched only when CPUID 0x80000001:EDX[31] says 3DNow! is present.

.const
ALIGN 8
four_f  dd 40800000h, 40800000h          ; 4.0f, 4.0f

.code
; void amd3dnow_mandel_pair(AmdPair* p)    rcx = p
; struct AmdPair { float cr[2]; float ci[2]; int32 maxIter; int32 pad; int32 count[2]; }
amd3dnow_mandel_pair PROC
    femms                                 ; fast switch into MMX/3DNow! state
    movq    mm2, qword ptr [rcx]          ; cr
    movq    mm3, qword ptr [rcx+8]        ; ci
    mov     edx, dword ptr [rcx+16]       ; maxIter
    pxor    mm0, mm0                      ; zr = 0
    pxor    mm1, mm1                      ; zi = 0
amd_start::                               ; Julia joins here with z = pixel
    pxor    mm4, mm4                      ; counts = 0
    pcmpeqd mm5, mm5                      ; active = all ones
    test    edx, edx
    jle     done

iter_loop:
    movq    mm6, mm0
    pfmul   mm6, mm0                      ; zr^2
    movq    mm7, mm1
    pfmul   mm7, mm1                      ; zi^2

    ; new zi = 2*zr*zi + ci  (old zr still in mm0)
    pfmul   mm1, mm0
    pfadd   mm1, mm1
    pfadd   mm1, mm3

    ; |z|^2 of the OLD z, escape test
    movq    mm0, mm6
    pfadd   mm0, mm7
    pfcmpgt mm0, qword ptr [four_f]       ; escaped = |z|^2 > 4
    pandn   mm0, mm5                      ; still = ~escaped & active
    movq    mm5, mm0
    psubd   mm4, mm5                      ; count += 1 where still active
    packssdw mm0, mm0
    movd    eax, mm0
    test    eax, eax
    jz      done

    ; new zr = zr^2 - zi^2 + cr
    movq    mm0, mm6
    pfsub   mm0, mm7
    pfadd   mm0, mm2

    dec     edx
    jnz     iter_loop

done:
    movq    qword ptr [rcx+24], mm4
    femms                                 ; leave MMX/3DNow! state for x87
    ret
amd3dnow_mandel_pair ENDP

; void amd3dnow_julia_pair(AmdPair* p): the same loop, started at z = (zr0 +32, zi0 +40).
amd3dnow_julia_pair PROC
    femms
    movq    mm2, qword ptr [rcx]
    movq    mm3, qword ptr [rcx+8]
    mov     edx, dword ptr [rcx+16]
    movq    mm0, qword ptr [rcx+32]
    movq    mm1, qword ptr [rcx+40]
    jmp     amd_start
amd3dnow_julia_pair ENDP

; ---------------------------------------------------------------------------
; Self-test stand-in: the exact same instruction sequence, translated 1:1 to
; SSE on the low 64 bits of XMM registers (pfmul->mulps, pfadd->addps,
; pfsub->subps, pfcmpgt->cmpnleps). Nothing modern can execute 3DNow!, so
; this verifies the register allocation and control flow above on any CPU.
; ---------------------------------------------------------------------------
amd3dnow_logic_check_pair PROC FRAME
    sub     rsp, 40                       ; xmm6/xmm7 are callee-saved on Win64
    .allocstack 40
    movdqa  xmmword ptr [rsp], xmm6
    .savexmm128 xmm6, 0
    movdqa  xmmword ptr [rsp+16], xmm7
    .savexmm128 xmm7, 16
    .endprolog
    movq    xmm2, qword ptr [rcx]
    movq    xmm3, qword ptr [rcx+8]
    mov     edx, dword ptr [rcx+16]
    pxor    xmm0, xmm0
    pxor    xmm1, xmm1
chk_start::
    pxor    xmm4, xmm4
    pcmpeqd xmm5, xmm5
    psrldq  xmm5, 8                       ; only the low two lanes are "pixels"
    test    edx, edx
    jle     chk_done
chk_loop:
    movaps  xmm6, xmm0
    mulps   xmm6, xmm0
    movaps  xmm7, xmm1
    mulps   xmm7, xmm1
    mulps   xmm1, xmm0
    addps   xmm1, xmm1
    addps   xmm1, xmm3
    movaps  xmm0, xmm6
    addps   xmm0, xmm7
    cmpnleps xmm0, xmmword ptr [four_x]
    pandn   xmm0, xmm5
    movdqa  xmm5, xmm0
    psubd   xmm4, xmm5
    packssdw xmm0, xmm0
    movd    eax, xmm0
    test    eax, eax
    jz      chk_done
    movaps  xmm0, xmm6
    subps   xmm0, xmm7
    addps   xmm0, xmm2
    dec     edx
    jnz     chk_loop
chk_done:
    movq    qword ptr [rcx+24], xmm4
    movdqa  xmm6, xmmword ptr [rsp]
    movdqa  xmm7, xmmword ptr [rsp+16]
    add     rsp, 40
    ret
amd3dnow_logic_check_pair ENDP

; The stand-in for amd3dnow_julia_pair: identical frame, joins the loop above.
amd3dnow_julia_logic_check_pair PROC FRAME
    sub     rsp, 40
    .allocstack 40
    movdqa  xmmword ptr [rsp], xmm6
    .savexmm128 xmm6, 0
    movdqa  xmmword ptr [rsp+16], xmm7
    .savexmm128 xmm7, 16
    .endprolog
    movq    xmm2, qword ptr [rcx]
    movq    xmm3, qword ptr [rcx+8]
    mov     edx, dword ptr [rcx+16]
    movq    xmm0, qword ptr [rcx+32]
    movq    xmm1, qword ptr [rcx+40]
    jmp     chk_start
amd3dnow_julia_logic_check_pair ENDP

.const
ALIGN 16
four_x  dd 40800000h, 40800000h, 40800000h, 40800000h

END
