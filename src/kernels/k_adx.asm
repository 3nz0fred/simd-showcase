; True dual-chain ADCX/ADOX + MULX 1024-bit x 1024-bit -> 2048-bit unsigned
; multiply (kLimbs = 16 qwords) for Win64 MASM.
;
; MSVC's _addcarryx_u64 intrinsics frequently serialize carries through CF or
; spill flags to GPRs. Hand-writing the inner schoolbook pass in MASM64 keeps
; two genuinely independent carry chains alive across the 16-limb pass:
;   - CF (ADCX) propagates the previous high product hi_{j-1} + lo_j
;   - OF (ADOX) propagates the running accumulator r[i+j]
; and MULX computes (hi_j, lo_j) = a[j] * b[i] without touching CF or OF.

MULX_INIT MACRO j, h_cur, h_prev
    mulx    h_cur, rax, qword ptr [rcx + (j)*8]
    adcx    rax, h_prev
    mov     qword ptr [r8 + (j)*8], rax
ENDM

MULX_STEP MACRO j, h_cur, h_prev
    mulx    h_cur, rax, qword ptr [rcx + (j)*8]
    adcx    rax, h_prev
    adox    rax, qword ptr [r8 + (j)*8]
    mov     qword ptr [r8 + (j)*8], rax
ENDM

.code

; extern "C" void bigmul_adx_asm(const uint64_t* a, const uint64_t* b, uint64_t* r)
; Win64 ABI: rcx = a (16 qwords), rdx = b (16 qwords), r8 = r (32 qwords)
bigmul_adx_asm PROC FRAME
    push    rbx
    .pushreg rbx
    push    rsi
    .pushreg rsi
    sub     rsp, 8
    .allocstack 8
    .endprolog

    mov     r9, rdx                         ; r9 = &b[0] (rdx holds b[i] for mulx)
    lea     rsi, [rdx + 128]                ; rsi = &b[16]
    xor     ebx, ebx                        ; rbx = 0 for carry-out into high limb

    ; i = 0: initialize r[0..16] = a[0..15] * b[0] (single carry chain on CF)
    mov     rdx, qword ptr [r9]
    xor     eax, eax                        ; CF = 0, OF = 0
    mulx    r10, rax, qword ptr [rcx]
    mov     qword ptr [r8], rax
    MULX_INIT  1, r11, r10
    MULX_INIT  2, r10, r11
    MULX_INIT  3, r11, r10
    MULX_INIT  4, r10, r11
    MULX_INIT  5, r11, r10
    MULX_INIT  6, r10, r11
    MULX_INIT  7, r11, r10
    MULX_INIT  8, r10, r11
    MULX_INIT  9, r11, r10
    MULX_INIT 10, r10, r11
    MULX_INIT 11, r11, r10
    MULX_INIT 12, r10, r11
    MULX_INIT 13, r11, r10
    MULX_INIT 14, r10, r11
    MULX_INIT 15, r11, r10
    adcx    r11, rbx
    mov     qword ptr [r8 + 128], r11

    add     r9, 8                           ; &b[1]
    add     r8, 8                           ; &r[1]

outer_loop:
    mov     rdx, qword ptr [r9]             ; rdx = b[i]
    xor     eax, eax                        ; clear both CF and OF

    ; j = 0: add lo_0 into r[i+0]; OF remains 0 entering j = 1
    mulx    r10, rax, qword ptr [rcx]
    adcx    rax, qword ptr [r8]
    mov     qword ptr [r8], rax

    ; j = 1..15: dual-chain accumulation (CF via ADCX, OF via ADOX)
    MULX_STEP  1, r11, r10
    MULX_STEP  2, r10, r11
    MULX_STEP  3, r11, r10
    MULX_STEP  4, r10, r11
    MULX_STEP  5, r11, r10
    MULX_STEP  6, r10, r11
    MULX_STEP  7, r11, r10
    MULX_STEP  8, r10, r11
    MULX_STEP  9, r11, r10
    MULX_STEP 10, r10, r11
    MULX_STEP 11, r11, r10
    MULX_STEP 12, r10, r11
    MULX_STEP 13, r11, r10
    MULX_STEP 14, r10, r11
    MULX_STEP 15, r11, r10

    ; Fold final CF and OF carries into hi_15 (guaranteed < 2^64)
    adcx    r11, rbx
    adox    r11, rbx
    mov     qword ptr [r8 + 128], r11

    add     r9, 8
    add     r8, 8
    cmp     r9, rsi
    jb      outer_loop

    add     rsp, 8
    pop     rsi
    pop     rbx
    ret
bigmul_adx_asm ENDP

END
