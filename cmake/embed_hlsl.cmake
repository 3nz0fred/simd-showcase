# cmake -DFILES=a.hlsl|b.hlsl -DHLSL=out.hlsl -DHEADER=out.h -DSYMBOL=name -P embed_hlsl.cmake
# Concatenates the shader files (no #include: the D3D11 path compiles the text at run time with D3DCompile)
# and writes both the combined .hlsl for dxc and a byte-array header for the exe.
string(REPLACE "|" ";" FILES "${FILES}")
set(text "")
foreach(f IN LISTS FILES)
  file(READ "${f}" part)
  string(APPEND text "${part}\n")
endforeach()
file(WRITE "${HLSL}" "${text}")
file(READ "${HLSL}" hex HEX)
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," bytes "${hex}")
file(WRITE "${HEADER}" "static const unsigned char ${SYMBOL}[] = {${bytes}0x00};\n")
