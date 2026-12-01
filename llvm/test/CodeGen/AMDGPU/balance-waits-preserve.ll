; RUN: opt -S -mtriple=amdgcn-amd-amdhsa -mcpu=gfx950 -passes=instcombine %s | FileCheck %s --check-prefix=INSTCOMBINE
; RUN: opt -S -mtriple=amdgcn-amd-amdhsa -mcpu=gfx950 -passes=early-cse %s | FileCheck %s --check-prefix=CSE
; RUN: opt -S -mtriple=amdgcn-amd-amdhsa -mcpu=gfx950 -passes=load-store-vectorizer %s | FileCheck %s --check-prefix=LSV
; RUN: opt -S -mtriple=amdgcn-amd-amdhsa -mcpu=gfx950 -passes=scalarize-masked-mem-intrin %s | FileCheck %s --check-prefix=MASKED

; The amdgpu.balance_waits key is carried by !mem.cache_hint, which is kept
; when loads are retyped, merged with an equally annotated load, vectorized or
; scalarized.

; INSTCOMBINE-LABEL: @retype(
; INSTCOMBINE: load <4 x i32>, ptr addrspace(1) %p, align 16, !mem.cache_hint ![[HINT:[0-9]+]]
define <4 x i32> @retype(ptr addrspace(1) %p) {
  %v = load <4 x float>, ptr addrspace(1) %p, align 16, !mem.cache_hint !0
  %i = bitcast <4 x float> %v to <4 x i32>
  ret <4 x i32> %i
}

; CSE-LABEL: @cse(
; CSE: %a = load i32, ptr addrspace(1) %p, align 4, !mem.cache_hint ![[HINT:[0-9]+]]
; CSE-NEXT: %s = add i32 %a, %a
define i32 @cse(ptr addrspace(1) %p) {
  %a = load i32, ptr addrspace(1) %p, align 4, !mem.cache_hint !0
  %b = load i32, ptr addrspace(1) %p, align 4, !mem.cache_hint !0
  %s = add i32 %a, %b
  ret i32 %s
}

; LSV-LABEL: @vectorize(
; LSV: load <2 x i32>, ptr addrspace(1) %p, align 8, !mem.cache_hint ![[HINT:[0-9]+]]
define i32 @vectorize(ptr addrspace(1) %p) {
  %q = getelementptr i32, ptr addrspace(1) %p, i64 1
  %a = load i32, ptr addrspace(1) %p, align 8, !mem.cache_hint !0
  %b = load i32, ptr addrspace(1) %q, align 4, !mem.cache_hint !0
  %s = add i32 %a, %b
  ret i32 %s
}

; MASKED-LABEL: @masked(
; MASKED: cond.load:
; MASKED: load i32, ptr addrspace(1) {{.*}}, !mem.cache_hint ![[HINT:[0-9]+]]
; MASKED: cond.load1:
; MASKED: load i32, ptr addrspace(1) {{.*}}, !mem.cache_hint ![[HINT]]
define <2 x i32> @masked(ptr addrspace(1) %p, <2 x i1> %mask) {
  %v = call <2 x i32> @llvm.masked.load.v2i32.p1(ptr addrspace(1) align 4 %p, <2 x i1> %mask, <2 x i32> zeroinitializer), !mem.cache_hint !0
  ret <2 x i32> %v
}

; INSTCOMBINE: ![[HINT]] = !{i32 0, ![[KEY:[0-9]+]]}
; INSTCOMBINE: ![[KEY]] = !{!"amdgpu.balance_waits", i32 1}
; CSE: ![[HINT]] = !{i32 0, ![[KEY:[0-9]+]]}
; CSE: ![[KEY]] = !{!"amdgpu.balance_waits", i32 1}
; LSV: ![[HINT]] = !{i32 0, ![[KEY:[0-9]+]]}
; LSV: ![[KEY]] = !{!"amdgpu.balance_waits", i32 1}
; MASKED: ![[HINT]] = !{i32 0, ![[KEY:[0-9]+]]}
; MASKED: ![[KEY]] = !{!"amdgpu.balance_waits", i32 1}

!0 = !{i32 0, !1}
!1 = !{!"amdgpu.balance_waits", i32 1}
