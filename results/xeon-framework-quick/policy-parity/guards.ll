; ModuleID = 'LLVMDialectModule'
source_filename = "LLVMDialectModule"

define i64 @nm_guard_0(double %0, i32 %1) {
  %3 = fcmp oge double %0, 0x3F87BAB1D866074D
  %4 = fcmp ole double %0, 0x3FA0E430022201B7
  %5 = and i1 %3, %4
  %6 = zext i1 %5 to i32
  %7 = select i1 %5, i32 2, i32 0
  %8 = or i32 %6, %7
  %9 = select i1 %5, i32 16, i32 0
  %10 = or i32 %8, %9
  %11 = and i32 %10, %1
  %12 = zext i32 %11 to i64
  %13 = shl i64 %12, 32
  %14 = or i64 %12, %13
  ret i64 %14
}

define i64 @nm_guard_1(double %0, i32 %1) {
  ret i64 0
}

define i64 @nm_guard_2(double %0, i32 %1) {
  %3 = fcmp oge double %0, 0x3F87BAB1D866074D
  %4 = fcmp ole double %0, 0x3FA0E430022201B7
  %5 = and i1 %3, %4
  %6 = zext i1 %5 to i32
  %7 = select i1 %5, i32 2, i32 0
  %8 = or i32 %6, %7
  %9 = select i1 %5, i32 4, i32 0
  %10 = or i32 %8, %9
  %11 = select i1 %5, i32 16, i32 0
  %12 = or i32 %10, %11
  %13 = and i32 %12, %1
  %14 = zext i32 %13 to i64
  %15 = shl i64 %14, 32
  %16 = or i64 %14, %15
  ret i64 %16
}

define i64 @nm_guard_3(double %0, i32 %1) {
  ret i64 0
}

define i64 @nm_guard_4(double %0, i32 %1) {
  %3 = fcmp oge double %0, 0x3F91DA9FB11522D6
  %4 = fcmp ole double %0, 0x3FA09ABF28EB2189
  %5 = and i1 %3, %4
  %6 = zext i1 %5 to i32
  %7 = select i1 %5, i32 2, i32 0
  %8 = or i32 %6, %7
  %9 = select i1 %5, i32 16, i32 0
  %10 = or i32 %8, %9
  %11 = and i32 %10, %1
  %12 = zext i32 %11 to i64
  %13 = shl i64 %12, 32
  %14 = or i64 %12, %13
  ret i64 %14
}

define i64 @nm_guard_5(double %0, i32 %1) {
  ret i64 0
}

define i64 @nm_guard_6(double %0, i32 %1) {
  %3 = fcmp oge double %0, 0x3F91DA9FB11522D6
  %4 = fcmp ole double %0, 0x3FA09ABF28EB2189
  %5 = and i1 %3, %4
  %6 = zext i1 %5 to i32
  %7 = select i1 %5, i32 2, i32 0
  %8 = or i32 %6, %7
  %9 = select i1 %5, i32 4, i32 0
  %10 = or i32 %8, %9
  %11 = select i1 %5, i32 16, i32 0
  %12 = or i32 %10, %11
  %13 = and i32 %12, %1
  %14 = zext i32 %13 to i64
  %15 = shl i64 %14, 32
  %16 = or i64 %14, %15
  ret i64 %16
}

define i64 @nm_guard_7(double %0, i32 %1) {
  ret i64 0
}

define i64 @nm_guard_8(double %0, i32 %1) {
  %3 = fcmp oge double %0, 0x3F90233710DBEEB8
  %4 = fcmp ole double %0, 0x3FA033597BDE8972
  %5 = and i1 %3, %4
  %6 = zext i1 %5 to i32
  %7 = select i1 %5, i32 2, i32 0
  %8 = or i32 %6, %7
  %9 = select i1 %5, i32 16, i32 0
  %10 = or i32 %8, %9
  %11 = and i32 %10, %1
  %12 = zext i32 %11 to i64
  %13 = shl i64 %12, 32
  %14 = or i64 %12, %13
  ret i64 %14
}

define i64 @nm_guard_9(double %0, i32 %1) {
  ret i64 0
}

define i64 @nm_guard_10(double %0, i32 %1) {
  %3 = fcmp oge double %0, 0x3F90233710DBEEB8
  %4 = fcmp ole double %0, 0x3FA033597BDE8972
  %5 = and i1 %3, %4
  %6 = zext i1 %5 to i32
  %7 = select i1 %5, i32 2, i32 0
  %8 = or i32 %6, %7
  %9 = select i1 %5, i32 4, i32 0
  %10 = or i32 %8, %9
  %11 = select i1 %5, i32 16, i32 0
  %12 = or i32 %10, %11
  %13 = and i32 %12, %1
  %14 = zext i32 %13 to i64
  %15 = shl i64 %14, 32
  %16 = or i64 %14, %15
  ret i64 %16
}

define i64 @nm_guard_11(double %0, i32 %1) {
  ret i64 0
}

define i64 @nm_guard_12(double %0, i32 %1) {
  %3 = fcmp oge double %0, 0x3F8E8DEBDB1DF7D6
  %4 = fcmp ole double %0, 0x3F9FAAC782970F3E
  %5 = and i1 %3, %4
  %6 = zext i1 %5 to i32
  %7 = select i1 %5, i32 2, i32 0
  %8 = or i32 %6, %7
  %9 = select i1 %5, i32 16, i32 0
  %10 = or i32 %8, %9
  %11 = and i32 %10, %1
  %12 = zext i32 %11 to i64
  %13 = shl i64 %12, 32
  %14 = or i64 %12, %13
  ret i64 %14
}

define i64 @nm_guard_13(double %0, i32 %1) {
  ret i64 0
}

define i64 @nm_guard_14(double %0, i32 %1) {
  %3 = fcmp oge double %0, 0x3F8E8DEBDB1DF7D6
  %4 = fcmp ole double %0, 0x3F9FAAC782970F3E
  %5 = and i1 %3, %4
  %6 = zext i1 %5 to i32
  %7 = select i1 %5, i32 2, i32 0
  %8 = or i32 %6, %7
  %9 = select i1 %5, i32 4, i32 0
  %10 = or i32 %8, %9
  %11 = select i1 %5, i32 16, i32 0
  %12 = or i32 %10, %11
  %13 = and i32 %12, %1
  %14 = zext i32 %13 to i64
  %15 = shl i64 %14, 32
  %16 = or i64 %14, %15
  ret i64 %16
}

define i64 @nm_guard_15(double %0, i32 %1) {
  ret i64 0
}

define i64 @nm_guard_16(double %0, i32 %1) {
  %3 = fcmp oge double %0, 0x3F8FECB21A94F27D
  %4 = fcmp ole double %0, 0x3FA0141929618183
  %5 = and i1 %3, %4
  %6 = zext i1 %5 to i32
  %7 = select i1 %5, i32 2, i32 0
  %8 = or i32 %6, %7
  %9 = select i1 %5, i32 16, i32 0
  %10 = or i32 %8, %9
  %11 = and i32 %10, %1
  %12 = zext i32 %11 to i64
  %13 = shl i64 %12, 32
  %14 = or i64 %12, %13
  ret i64 %14
}

define i64 @nm_guard_17(double %0, i32 %1) {
  ret i64 0
}

define i64 @nm_guard_18(double %0, i32 %1) {
  %3 = fcmp oge double %0, 0x3F8FECB21A94F27D
  %4 = fcmp ole double %0, 0x3FA0141929618183
  %5 = and i1 %3, %4
  %6 = zext i1 %5 to i32
  %7 = select i1 %5, i32 2, i32 0
  %8 = or i32 %6, %7
  %9 = select i1 %5, i32 4, i32 0
  %10 = or i32 %8, %9
  %11 = select i1 %5, i32 16, i32 0
  %12 = or i32 %10, %11
  %13 = and i32 %12, %1
  %14 = zext i32 %13 to i64
  %15 = shl i64 %14, 32
  %16 = or i64 %14, %15
  ret i64 %16
}

define i64 @nm_guard_19(double %0, i32 %1) {
  ret i64 0
}

define i64 @nm_guard_20(double %0, i32 %1) {
  %3 = fcmp oge double %0, 0x3F8AAA5FB7F2EFDE
  %4 = fcmp ole double %0, 0x3FA06871E764BA18
  %5 = and i1 %3, %4
  %6 = zext i1 %5 to i32
  %7 = select i1 %5, i32 2, i32 0
  %8 = or i32 %6, %7
  %9 = select i1 %5, i32 16, i32 0
  %10 = or i32 %8, %9
  %11 = and i32 %10, %1
  %12 = zext i32 %11 to i64
  %13 = shl i64 %12, 32
  %14 = or i64 %12, %13
  ret i64 %14
}

define i64 @nm_guard_21(double %0, i32 %1) {
  ret i64 0
}

define i64 @nm_guard_22(double %0, i32 %1) {
  %3 = fcmp oge double %0, 0x3F8AAA5FB7F2EFDE
  %4 = fcmp ole double %0, 0x3FA06871E764BA18
  %5 = and i1 %3, %4
  %6 = zext i1 %5 to i32
  %7 = select i1 %5, i32 2, i32 0
  %8 = or i32 %6, %7
  %9 = select i1 %5, i32 4, i32 0
  %10 = or i32 %8, %9
  %11 = select i1 %5, i32 16, i32 0
  %12 = or i32 %10, %11
  %13 = and i32 %12, %1
  %14 = zext i32 %13 to i64
  %15 = shl i64 %14, 32
  %16 = or i64 %14, %15
  ret i64 %16
}

define i64 @nm_guard_23(double %0, i32 %1) {
  ret i64 0
}

define i64 @nm_guard_24(double %0, i32 %1) {
  %3 = fcmp oge double %0, 0x3F8C0C2A8DBCE186
  %4 = fcmp ole double %0, 0x3FA0124ABA5CA9DC
  %5 = and i1 %3, %4
  %6 = zext i1 %5 to i32
  %7 = select i1 %5, i32 2, i32 0
  %8 = or i32 %6, %7
  %9 = select i1 %5, i32 16, i32 0
  %10 = or i32 %8, %9
  %11 = and i32 %10, %1
  %12 = zext i32 %11 to i64
  %13 = shl i64 %12, 32
  %14 = or i64 %12, %13
  ret i64 %14
}

define i64 @nm_guard_25(double %0, i32 %1) {
  ret i64 0
}

define i64 @nm_guard_26(double %0, i32 %1) {
  %3 = fcmp oge double %0, 0x3F8C0C2A8DBCE186
  %4 = fcmp ole double %0, 0x3FA0124ABA5CA9DC
  %5 = and i1 %3, %4
  %6 = zext i1 %5 to i32
  %7 = select i1 %5, i32 2, i32 0
  %8 = or i32 %6, %7
  %9 = select i1 %5, i32 4, i32 0
  %10 = or i32 %8, %9
  %11 = select i1 %5, i32 16, i32 0
  %12 = or i32 %10, %11
  %13 = and i32 %12, %1
  %14 = zext i32 %13 to i64
  %15 = shl i64 %14, 32
  %16 = or i64 %14, %15
  ret i64 %16
}

define i64 @nm_guard_27(double %0, i32 %1) {
  ret i64 0
}

define i64 @nm_guard_28(double %0, i32 %1) {
  %3 = fcmp oge double %0, 0x3F8E3266C6B87603
  %4 = fcmp ole double %0, 0x3FA01977CE97F612
  %5 = and i1 %3, %4
  %6 = zext i1 %5 to i32
  %7 = select i1 %5, i32 2, i32 0
  %8 = or i32 %6, %7
  %9 = select i1 %5, i32 16, i32 0
  %10 = or i32 %8, %9
  %11 = and i32 %10, %1
  %12 = zext i32 %11 to i64
  %13 = shl i64 %12, 32
  %14 = or i64 %12, %13
  ret i64 %14
}

define i64 @nm_guard_29(double %0, i32 %1) {
  ret i64 0
}

define i64 @nm_guard_30(double %0, i32 %1) {
  %3 = fcmp oge double %0, 0x3F8E3266C6B87603
  %4 = fcmp ole double %0, 0x3FA01977CE97F612
  %5 = and i1 %3, %4
  %6 = zext i1 %5 to i32
  %7 = select i1 %5, i32 2, i32 0
  %8 = or i32 %6, %7
  %9 = select i1 %5, i32 4, i32 0
  %10 = or i32 %8, %9
  %11 = select i1 %5, i32 16, i32 0
  %12 = or i32 %10, %11
  %13 = and i32 %12, %1
  %14 = zext i32 %13 to i64
  %15 = shl i64 %14, 32
  %16 = or i64 %14, %15
  ret i64 %16
}

define i64 @nm_guard_31(double %0, i32 %1) {
  ret i64 0
}

define i64 @nm_guard_32(double %0, i32 %1) {
  %3 = fcmp oge double %0, 0x3F8DEF8D78E1BFBA
  %4 = fcmp ole double %0, 0x3F9FE93AC6CD6675
  %5 = and i1 %3, %4
  %6 = zext i1 %5 to i32
  %7 = select i1 %5, i32 2, i32 0
  %8 = or i32 %6, %7
  %9 = select i1 %5, i32 16, i32 0
  %10 = or i32 %8, %9
  %11 = and i32 %10, %1
  %12 = zext i32 %11 to i64
  %13 = shl i64 %12, 32
  %14 = or i64 %12, %13
  ret i64 %14
}

define i64 @nm_guard_33(double %0, i32 %1) {
  ret i64 0
}

define i64 @nm_guard_34(double %0, i32 %1) {
  %3 = fcmp oge double %0, 0x3F8DEF8D78E1BFBA
  %4 = fcmp ole double %0, 0x3F9FE93AC6CD6675
  %5 = and i1 %3, %4
  %6 = zext i1 %5 to i32
  %7 = select i1 %5, i32 2, i32 0
  %8 = or i32 %6, %7
  %9 = select i1 %5, i32 4, i32 0
  %10 = or i32 %8, %9
  %11 = select i1 %5, i32 16, i32 0
  %12 = or i32 %10, %11
  %13 = and i32 %12, %1
  %14 = zext i32 %13 to i64
  %15 = shl i64 %14, 32
  %16 = or i64 %14, %15
  ret i64 %16
}

define i64 @nm_guard_35(double %0, i32 %1) {
  ret i64 0
}

define i64 @nm_guard_36(double %0, i32 %1) {
  %3 = fcmp oge double %0, 0x3F8D2E50AC7CE41E
  %4 = fcmp ole double %0, 0x3FA00554B0620173
  %5 = and i1 %3, %4
  %6 = zext i1 %5 to i32
  %7 = select i1 %5, i32 2, i32 0
  %8 = or i32 %6, %7
  %9 = select i1 %5, i32 16, i32 0
  %10 = or i32 %8, %9
  %11 = and i32 %10, %1
  %12 = zext i32 %11 to i64
  %13 = shl i64 %12, 32
  %14 = or i64 %12, %13
  ret i64 %14
}

define i64 @nm_guard_37(double %0, i32 %1) {
  ret i64 0
}

define i64 @nm_guard_38(double %0, i32 %1) {
  %3 = fcmp oge double %0, 0x3F8D2E50AC7CE41E
  %4 = fcmp ole double %0, 0x3FA00554B0620173
  %5 = and i1 %3, %4
  %6 = zext i1 %5 to i32
  %7 = select i1 %5, i32 2, i32 0
  %8 = or i32 %6, %7
  %9 = select i1 %5, i32 4, i32 0
  %10 = or i32 %8, %9
  %11 = select i1 %5, i32 16, i32 0
  %12 = or i32 %10, %11
  %13 = and i32 %12, %1
  %14 = zext i32 %13 to i64
  %15 = shl i64 %14, 32
  %16 = or i64 %14, %15
  ret i64 %16
}

define i64 @nm_guard_39(double %0, i32 %1) {
  ret i64 0
}

define i64 @nm_guard_40(double %0, i32 %1) {
  %3 = fcmp oge double %0, 0x3F8D1E3B428A47C7
  %4 = fcmp ole double %0, 0x3FA014981BAE3617
  %5 = and i1 %3, %4
  %6 = zext i1 %5 to i32
  %7 = select i1 %5, i32 2, i32 0
  %8 = or i32 %6, %7
  %9 = select i1 %5, i32 4, i32 0
  %10 = fmul double %0, 0x3FC90184EDCC8838
  %11 = fadd double %10, 0x3FB3E052AB3DB025
  %12 = fcmp oge double %11, 0xFFEFFFFFFFFFFFFF
  %13 = fcmp ole double %11, 0x7FEFFFFFFFFFFFFF
  %14 = and i1 %12, %13
  %15 = fcmp ogt double %11, 0.000000e+00
  %16 = select i1 %15, double %11, double 0.000000e+00
  %17 = fadd double %16, 0x3F93F31244548300
  %18 = fcmp ole double %17, 1.000000e-01
  %19 = and i1 %14, %18
  %20 = and i1 %5, %19
  %21 = select i1 %20, i32 4, i32 0
  %22 = or i32 %8, %9
  %23 = or i32 %8, %21
  %24 = select i1 %5, i32 16, i32 0
  %25 = or i32 %22, %24
  %26 = or i32 %23, %24
  %27 = and i32 %25, %1
  %28 = and i32 %26, %1
  %29 = zext i32 %27 to i64
  %30 = zext i32 %28 to i64
  %31 = shl i64 %30, 32
  %32 = or i64 %29, %31
  ret i64 %32
}

define i64 @nm_guard_41(double %0, i32 %1) {
  ret i64 0
}

define i64 @nm_guard_42(double %0, i32 %1) {
  %3 = fcmp oge double %0, 0x3F8D1E3B428A47C7
  %4 = fcmp ole double %0, 0x3FA014981BAE3617
  %5 = and i1 %3, %4
  %6 = zext i1 %5 to i32
  %7 = select i1 %5, i32 2, i32 0
  %8 = or i32 %6, %7
  %9 = select i1 %5, i32 4, i32 0
  %10 = or i32 %8, %9
  %11 = select i1 %5, i32 16, i32 0
  %12 = or i32 %10, %11
  %13 = and i32 %12, %1
  %14 = zext i32 %13 to i64
  %15 = shl i64 %14, 32
  %16 = or i64 %14, %15
  ret i64 %16
}

define i64 @nm_guard_43(double %0, i32 %1) {
  ret i64 0
}

define i64 @nm_guard_44(double %0, i32 %1) {
  %3 = fcmp oge double %0, 0x3F8874EA2BD7B51C
  %4 = fcmp ole double %0, 0x3FA025AA39DB8EEA
  %5 = and i1 %3, %4
  %6 = zext i1 %5 to i32
  %7 = select i1 %5, i32 2, i32 0
  %8 = or i32 %6, %7
  %9 = select i1 %5, i32 16, i32 0
  %10 = or i32 %8, %9
  %11 = and i32 %10, %1
  %12 = zext i32 %11 to i64
  %13 = shl i64 %12, 32
  %14 = or i64 %12, %13
  ret i64 %14
}

define i64 @nm_guard_45(double %0, i32 %1) {
  ret i64 0
}

define i64 @nm_guard_46(double %0, i32 %1) {
  %3 = fcmp oge double %0, 0x3F8874EA2BD7B51C
  %4 = fcmp ole double %0, 0x3FA025AA39DB8EEA
  %5 = and i1 %3, %4
  %6 = zext i1 %5 to i32
  %7 = select i1 %5, i32 2, i32 0
  %8 = or i32 %6, %7
  %9 = select i1 %5, i32 4, i32 0
  %10 = or i32 %8, %9
  %11 = select i1 %5, i32 16, i32 0
  %12 = or i32 %10, %11
  %13 = and i32 %12, %1
  %14 = zext i32 %13 to i64
  %15 = shl i64 %14, 32
  %16 = or i64 %14, %15
  ret i64 %16
}

define i64 @nm_guard_47(double %0, i32 %1) {
  ret i64 0
}

define i64 @nm_guard_48(double %0, i32 %1) {
  %3 = fcmp oge double %0, 0x3F86E1819D18C500
  %4 = fcmp ole double %0, 0x3FA00409D28A7253
  %5 = and i1 %3, %4
  %6 = zext i1 %5 to i32
  %7 = select i1 %5, i32 2, i32 0
  %8 = or i32 %6, %7
  %9 = select i1 %5, i32 16, i32 0
  %10 = or i32 %8, %9
  %11 = and i32 %10, %1
  %12 = zext i32 %11 to i64
  %13 = shl i64 %12, 32
  %14 = or i64 %12, %13
  ret i64 %14
}

define i64 @nm_guard_49(double %0, i32 %1) {
  ret i64 0
}

define i64 @nm_guard_50(double %0, i32 %1) {
  %3 = fcmp oge double %0, 0x3F86E1819D18C500
  %4 = fcmp ole double %0, 0x3FA00409D28A7253
  %5 = and i1 %3, %4
  %6 = zext i1 %5 to i32
  %7 = select i1 %5, i32 2, i32 0
  %8 = or i32 %6, %7
  %9 = select i1 %5, i32 4, i32 0
  %10 = fmul double %0, 0x3FD42970A2433429
  %11 = fadd double %10, 0x3FAE8ECCAA5F1ACA
  %12 = fcmp oge double %11, 0xFFEFFFFFFFFFFFFF
  %13 = fcmp ole double %11, 0x7FEFFFFFFFFFFFFF
  %14 = and i1 %12, %13
  %15 = fcmp ogt double %11, 0.000000e+00
  %16 = select i1 %15, double %11, double 0.000000e+00
  %17 = fadd double %16, 0x3FA0C2CCB0698CFE
  %18 = fcmp ole double %17, 1.000000e-01
  %19 = and i1 %14, %18
  %20 = and i1 %5, %19
  %21 = select i1 %20, i32 4, i32 0
  %22 = or i32 %8, %9
  %23 = or i32 %8, %21
  %24 = select i1 %5, i32 16, i32 0
  %25 = or i32 %22, %24
  %26 = or i32 %23, %24
  %27 = and i32 %25, %1
  %28 = and i32 %26, %1
  %29 = zext i32 %27 to i64
  %30 = zext i32 %28 to i64
  %31 = shl i64 %30, 32
  %32 = or i64 %29, %31
  ret i64 %32
}

define i64 @nm_guard_51(double %0, i32 %1) {
  ret i64 0
}

define i64 @nm_guard_52(double %0, i32 %1) {
  %3 = fcmp oge double %0, 0x3F858516F1B7E9DF
  %4 = fcmp ole double %0, 0x3F9FF62EAB5577ED
  %5 = and i1 %3, %4
  %6 = zext i1 %5 to i32
  %7 = select i1 %5, i32 2, i32 0
  %8 = or i32 %6, %7
  %9 = select i1 %5, i32 16, i32 0
  %10 = or i32 %8, %9
  %11 = and i32 %10, %1
  %12 = zext i32 %11 to i64
  %13 = shl i64 %12, 32
  %14 = or i64 %12, %13
  ret i64 %14
}

define i64 @nm_guard_53(double %0, i32 %1) {
  ret i64 0
}

define i64 @nm_guard_54(double %0, i32 %1) {
  %3 = fcmp oge double %0, 0x3F858516F1B7E9DF
  %4 = fcmp ole double %0, 0x3F9FF62EAB5577ED
  %5 = and i1 %3, %4
  %6 = zext i1 %5 to i32
  %7 = select i1 %5, i32 2, i32 0
  %8 = or i32 %6, %7
  %9 = select i1 %5, i32 16, i32 0
  %10 = or i32 %8, %9
  %11 = and i32 %10, %1
  %12 = zext i32 %11 to i64
  %13 = shl i64 %12, 32
  %14 = or i64 %12, %13
  ret i64 %14
}

define i64 @nm_guard_55(double %0, i32 %1) {
  ret i64 0
}

define i64 @nm_guard_56(double %0, i32 %1) {
  %3 = fcmp oge double %0, 0x3F8A25BEC1B8D508
  %4 = fcmp ole double %0, 0x3FA026337D9AF963
  %5 = and i1 %3, %4
  %6 = zext i1 %5 to i32
  %7 = select i1 %5, i32 2, i32 0
  %8 = or i32 %6, %7
  %9 = select i1 %5, i32 4, i32 0
  %10 = or i32 %8, %9
  %11 = select i1 %5, i32 16, i32 0
  %12 = or i32 %10, %11
  %13 = and i32 %12, %1
  %14 = zext i32 %13 to i64
  %15 = shl i64 %14, 32
  %16 = or i64 %14, %15
  ret i64 %16
}

define i64 @nm_guard_57(double %0, i32 %1) {
  ret i64 0
}

define i64 @nm_guard_58(double %0, i32 %1) {
  %3 = fcmp oge double %0, 0x3F8A25BEC1B8D508
  %4 = fcmp ole double %0, 0x3FA026337D9AF963
  %5 = and i1 %3, %4
  %6 = zext i1 %5 to i32
  %7 = select i1 %5, i32 2, i32 0
  %8 = or i32 %6, %7
  %9 = select i1 %5, i32 4, i32 0
  %10 = or i32 %8, %9
  %11 = select i1 %5, i32 16, i32 0
  %12 = or i32 %10, %11
  %13 = and i32 %12, %1
  %14 = zext i32 %13 to i64
  %15 = shl i64 %14, 32
  %16 = or i64 %14, %15
  ret i64 %16
}

define i64 @nm_guard_59(double %0, i32 %1) {
  ret i64 0
}

define i64 @nm_guard_60(double %0, i32 %1) {
  %3 = fcmp oge double %0, 0x3F87D99C9DF56EDD
  %4 = fcmp ole double %0, 0x3F9F6594A5E80619
  %5 = and i1 %3, %4
  %6 = zext i1 %5 to i32
  %7 = select i1 %5, i32 2, i32 0
  %8 = or i32 %6, %7
  %9 = select i1 %5, i32 4, i32 0
  %10 = or i32 %8, %9
  %11 = select i1 %5, i32 16, i32 0
  %12 = or i32 %10, %11
  %13 = and i32 %12, %1
  %14 = zext i32 %13 to i64
  %15 = shl i64 %14, 32
  %16 = or i64 %14, %15
  ret i64 %16
}

define i64 @nm_guard_61(double %0, i32 %1) {
  ret i64 0
}

define i64 @nm_guard_62(double %0, i32 %1) {
  %3 = fcmp oge double %0, 0x3F87D99C9DF56EDD
  %4 = fcmp ole double %0, 0x3F9F6594A5E80619
  %5 = and i1 %3, %4
  %6 = zext i1 %5 to i32
  %7 = select i1 %5, i32 2, i32 0
  %8 = or i32 %6, %7
  %9 = select i1 %5, i32 4, i32 0
  %10 = or i32 %8, %9
  %11 = select i1 %5, i32 16, i32 0
  %12 = or i32 %10, %11
  %13 = and i32 %12, %1
  %14 = zext i32 %13 to i64
  %15 = shl i64 %14, 32
  %16 = or i64 %14, %15
  ret i64 %16
}

define i64 @nm_guard_63(double %0, i32 %1) {
  ret i64 0
}

define i64 @nm_guard_64(double %0, i32 %1) {
  %3 = fcmp oge double %0, 0x3F871DE00B9A7402
  %4 = fcmp ole double %0, 0x3F9F0ACB3D32AA30
  %5 = and i1 %3, %4
  %6 = zext i1 %5 to i32
  %7 = select i1 %5, i32 2, i32 0
  %8 = or i32 %6, %7
  %9 = select i1 %5, i32 4, i32 0
  %10 = or i32 %8, %9
  %11 = select i1 %5, i32 16, i32 0
  %12 = or i32 %10, %11
  %13 = and i32 %12, %1
  %14 = zext i32 %13 to i64
  %15 = shl i64 %14, 32
  %16 = or i64 %14, %15
  ret i64 %16
}

define i64 @nm_guard_65(double %0, i32 %1) {
  ret i64 0
}

define i64 @nm_guard_66(double %0, i32 %1) {
  %3 = fcmp oge double %0, 0x3F871DE00B9A7402
  %4 = fcmp ole double %0, 0x3F9F0ACB3D32AA30
  %5 = and i1 %3, %4
  %6 = zext i1 %5 to i32
  %7 = select i1 %5, i32 2, i32 0
  %8 = or i32 %6, %7
  %9 = select i1 %5, i32 4, i32 0
  %10 = or i32 %8, %9
  %11 = select i1 %5, i32 16, i32 0
  %12 = or i32 %10, %11
  %13 = and i32 %12, %1
  %14 = zext i32 %13 to i64
  %15 = shl i64 %14, 32
  %16 = or i64 %14, %15
  ret i64 %16
}

define i64 @nm_guard_67(double %0, i32 %1) {
  ret i64 0
}

define i64 @nm_guard_68(double %0, i32 %1) {
  %3 = fcmp oge double %0, 0x3F88B8FF58418D66
  %4 = fcmp ole double %0, 0x3F9DD25ADD906B17
  %5 = and i1 %3, %4
  %6 = zext i1 %5 to i32
  %7 = select i1 %5, i32 2, i32 0
  %8 = or i32 %6, %7
  %9 = select i1 %5, i32 4, i32 0
  %10 = or i32 %8, %9
  %11 = select i1 %5, i32 16, i32 0
  %12 = or i32 %10, %11
  %13 = and i32 %12, %1
  %14 = zext i32 %13 to i64
  %15 = shl i64 %14, 32
  %16 = or i64 %14, %15
  ret i64 %16
}

define i64 @nm_guard_69(double %0, i32 %1) {
  ret i64 0
}

define i64 @nm_guard_70(double %0, i32 %1) {
  %3 = fcmp oge double %0, 0x3F88B8FF58418D66
  %4 = fcmp ole double %0, 0x3F9DD25ADD906B17
  %5 = and i1 %3, %4
  %6 = zext i1 %5 to i32
  %7 = select i1 %5, i32 2, i32 0
  %8 = or i32 %6, %7
  %9 = select i1 %5, i32 4, i32 0
  %10 = or i32 %8, %9
  %11 = select i1 %5, i32 16, i32 0
  %12 = or i32 %10, %11
  %13 = and i32 %12, %1
  %14 = zext i32 %13 to i64
  %15 = shl i64 %14, 32
  %16 = or i64 %14, %15
  ret i64 %16
}

define i64 @nm_guard_71(double %0, i32 %1) {
  ret i64 0
}

define i64 @nm_guard_72(double %0, i32 %1) {
  %3 = fcmp oge double %0, 0x3F88D65A0187E324
  %4 = fcmp ole double %0, 0x3F9D5F6B401162B7
  %5 = and i1 %3, %4
  %6 = zext i1 %5 to i32
  %7 = select i1 %5, i32 2, i32 0
  %8 = or i32 %6, %7
  %9 = select i1 %5, i32 4, i32 0
  %10 = or i32 %8, %9
  %11 = select i1 %5, i32 16, i32 0
  %12 = or i32 %10, %11
  %13 = and i32 %12, %1
  %14 = zext i32 %13 to i64
  %15 = shl i64 %14, 32
  %16 = or i64 %14, %15
  ret i64 %16
}

define i64 @nm_guard_73(double %0, i32 %1) {
  ret i64 0
}

define i64 @nm_guard_74(double %0, i32 %1) {
  %3 = fcmp oge double %0, 0x3F88D65A0187E324
  %4 = fcmp ole double %0, 0x3F9D5F6B401162B7
  %5 = and i1 %3, %4
  %6 = zext i1 %5 to i32
  %7 = select i1 %5, i32 2, i32 0
  %8 = or i32 %6, %7
  %9 = select i1 %5, i32 4, i32 0
  %10 = or i32 %8, %9
  %11 = select i1 %5, i32 16, i32 0
  %12 = or i32 %10, %11
  %13 = and i32 %12, %1
  %14 = zext i32 %13 to i64
  %15 = shl i64 %14, 32
  %16 = or i64 %14, %15
  ret i64 %16
}

define i64 @nm_guard_75(double %0, i32 %1) {
  ret i64 0
}

define i64 @nm_guard_76(double %0, i32 %1) {
  %3 = fcmp oge double %0, 0x3F8720F0581E7DA7
  %4 = fcmp ole double %0, 0x3F9CF14A86B24316
  %5 = and i1 %3, %4
  %6 = zext i1 %5 to i32
  %7 = select i1 %5, i32 2, i32 0
  %8 = or i32 %6, %7
  %9 = select i1 %5, i32 4, i32 0
  %10 = or i32 %8, %9
  %11 = select i1 %5, i32 16, i32 0
  %12 = or i32 %10, %11
  %13 = and i32 %12, %1
  %14 = zext i32 %13 to i64
  %15 = shl i64 %14, 32
  %16 = or i64 %14, %15
  ret i64 %16
}

define i64 @nm_guard_77(double %0, i32 %1) {
  ret i64 0
}

define i64 @nm_guard_78(double %0, i32 %1) {
  %3 = fcmp oge double %0, 0x3F8720F0581E7DA7
  %4 = fcmp ole double %0, 0x3F9CF14A86B24316
  %5 = and i1 %3, %4
  %6 = zext i1 %5 to i32
  %7 = select i1 %5, i32 2, i32 0
  %8 = or i32 %6, %7
  %9 = select i1 %5, i32 4, i32 0
  %10 = or i32 %8, %9
  %11 = select i1 %5, i32 16, i32 0
  %12 = or i32 %10, %11
  %13 = and i32 %12, %1
  %14 = zext i32 %13 to i64
  %15 = shl i64 %14, 32
  %16 = or i64 %14, %15
  ret i64 %16
}

define i64 @nm_guard_79(double %0, i32 %1) {
  ret i64 0
}

define i64 @nm_guard_80(double %0, i32 %1) {
  %3 = fcmp oge double %0, 0x3F87708E1889E115
  %4 = fcmp ole double %0, 0x3F9D7549F81A84B9
  %5 = and i1 %3, %4
  %6 = zext i1 %5 to i32
  %7 = select i1 %5, i32 2, i32 0
  %8 = or i32 %6, %7
  %9 = select i1 %5, i32 4, i32 0
  %10 = or i32 %8, %9
  %11 = select i1 %5, i32 16, i32 0
  %12 = or i32 %10, %11
  %13 = and i32 %12, %1
  %14 = zext i32 %13 to i64
  %15 = shl i64 %14, 32
  %16 = or i64 %14, %15
  ret i64 %16
}

define i64 @nm_guard_81(double %0, i32 %1) {
  ret i64 0
}

define i64 @nm_guard_82(double %0, i32 %1) {
  %3 = fcmp oge double %0, 0x3F87708E1889E115
  %4 = fcmp ole double %0, 0x3F9D7549F81A84B9
  %5 = and i1 %3, %4
  %6 = zext i1 %5 to i32
  %7 = select i1 %5, i32 2, i32 0
  %8 = or i32 %6, %7
  %9 = select i1 %5, i32 4, i32 0
  %10 = or i32 %8, %9
  %11 = select i1 %5, i32 16, i32 0
  %12 = or i32 %10, %11
  %13 = and i32 %12, %1
  %14 = zext i32 %13 to i64
  %15 = shl i64 %14, 32
  %16 = or i64 %14, %15
  ret i64 %16
}

define i64 @nm_guard_83(double %0, i32 %1) {
  ret i64 0
}

define i64 @nm_guard_84(double %0, i32 %1) {
  %3 = fcmp oge double %0, 0x3F88DFC1CCBD7D5B
  %4 = fcmp ole double %0, 0x3F9C5646B51A0DC6
  %5 = and i1 %3, %4
  %6 = zext i1 %5 to i32
  %7 = select i1 %5, i32 2, i32 0
  %8 = or i32 %6, %7
  %9 = select i1 %5, i32 4, i32 0
  %10 = or i32 %8, %9
  %11 = select i1 %5, i32 16, i32 0
  %12 = or i32 %10, %11
  %13 = and i32 %12, %1
  %14 = zext i32 %13 to i64
  %15 = shl i64 %14, 32
  %16 = or i64 %14, %15
  ret i64 %16
}

define i64 @nm_guard_85(double %0, i32 %1) {
  ret i64 0
}

define i64 @nm_guard_86(double %0, i32 %1) {
  %3 = fcmp oge double %0, 0x3F88DFC1CCBD7D5B
  %4 = fcmp ole double %0, 0x3F9C5646B51A0DC6
  %5 = and i1 %3, %4
  %6 = zext i1 %5 to i32
  %7 = select i1 %5, i32 2, i32 0
  %8 = or i32 %6, %7
  %9 = select i1 %5, i32 4, i32 0
  %10 = or i32 %8, %9
  %11 = select i1 %5, i32 16, i32 0
  %12 = or i32 %10, %11
  %13 = and i32 %12, %1
  %14 = zext i32 %13 to i64
  %15 = shl i64 %14, 32
  %16 = or i64 %14, %15
  ret i64 %16
}

define i64 @nm_guard_87(double %0, i32 %1) {
  ret i64 0
}

define i64 @nm_guard_88(double %0, i32 %1) {
  %3 = fcmp oge double %0, 0x3F89564A6FC9EE2D
  %4 = fcmp ole double %0, 0x3F9C1BB23B620602
  %5 = and i1 %3, %4
  %6 = zext i1 %5 to i32
  %7 = select i1 %5, i32 2, i32 0
  %8 = or i32 %6, %7
  %9 = select i1 %5, i32 4, i32 0
  %10 = or i32 %8, %9
  %11 = select i1 %5, i32 16, i32 0
  %12 = or i32 %10, %11
  %13 = and i32 %12, %1
  %14 = zext i32 %13 to i64
  %15 = shl i64 %14, 32
  %16 = or i64 %14, %15
  ret i64 %16
}

define i64 @nm_guard_89(double %0, i32 %1) {
  ret i64 0
}

define i64 @nm_guard_90(double %0, i32 %1) {
  %3 = fcmp oge double %0, 0x3F89564A6FC9EE2D
  %4 = fcmp ole double %0, 0x3F9C1BB23B620602
  %5 = and i1 %3, %4
  %6 = zext i1 %5 to i32
  %7 = select i1 %5, i32 2, i32 0
  %8 = or i32 %6, %7
  %9 = select i1 %5, i32 4, i32 0
  %10 = or i32 %8, %9
  %11 = select i1 %5, i32 16, i32 0
  %12 = or i32 %10, %11
  %13 = and i32 %12, %1
  %14 = zext i32 %13 to i64
  %15 = shl i64 %14, 32
  %16 = or i64 %14, %15
  ret i64 %16
}

define i64 @nm_guard_91(double %0, i32 %1) {
  ret i64 0
}

define i64 @nm_guard_92(double %0, i32 %1) {
  %3 = fcmp oge double %0, 0x3F88FE83F86BCDC8
  %4 = fcmp ole double %0, 0x3F9CA9D837553DF1
  %5 = and i1 %3, %4
  %6 = zext i1 %5 to i32
  %7 = select i1 %5, i32 2, i32 0
  %8 = or i32 %6, %7
  %9 = select i1 %5, i32 4, i32 0
  %10 = or i32 %8, %9
  %11 = select i1 %5, i32 16, i32 0
  %12 = or i32 %10, %11
  %13 = and i32 %12, %1
  %14 = zext i32 %13 to i64
  %15 = shl i64 %14, 32
  %16 = or i64 %14, %15
  ret i64 %16
}

define i64 @nm_guard_93(double %0, i32 %1) {
  ret i64 0
}

define i64 @nm_guard_94(double %0, i32 %1) {
  %3 = fcmp oge double %0, 0x3F88FE83F86BCDC8
  %4 = fcmp ole double %0, 0x3F9CA9D837553DF1
  %5 = and i1 %3, %4
  %6 = zext i1 %5 to i32
  %7 = select i1 %5, i32 2, i32 0
  %8 = or i32 %6, %7
  %9 = select i1 %5, i32 4, i32 0
  %10 = or i32 %8, %9
  %11 = select i1 %5, i32 16, i32 0
  %12 = or i32 %10, %11
  %13 = and i32 %12, %1
  %14 = zext i32 %13 to i64
  %15 = shl i64 %14, 32
  %16 = or i64 %14, %15
  ret i64 %16
}

define i64 @nm_guard_95(double %0, i32 %1) {
  ret i64 0
}

define i64 @nm_guard_96(double %0, i32 %1) {
  %3 = fcmp oge double %0, 0x3F85DC2DDEB84801
  %4 = fcmp ole double %0, 0x3F9C5D02031BA35E
  %5 = and i1 %3, %4
  %6 = zext i1 %5 to i32
  %7 = select i1 %5, i32 2, i32 0
  %8 = or i32 %6, %7
  %9 = select i1 %5, i32 4, i32 0
  %10 = fmul double %0, 0x3FD9C0225D83F45B
  %11 = fadd double %10, 0x3FB285398DE22752
  %12 = fcmp oge double %11, 0xFFEFFFFFFFFFFFFF
  %13 = fcmp ole double %11, 0x7FEFFFFFFFFFFFFF
  %14 = and i1 %12, %13
  %15 = fcmp ogt double %11, 0.000000e+00
  %16 = select i1 %15, double %11, double 0.000000e+00
  %17 = fadd double %16, 0x3F92E6A000DE1154
  %18 = fcmp ole double %17, 1.000000e-01
  %19 = and i1 %14, %18
  %20 = and i1 %5, %19
  %21 = select i1 %20, i32 4, i32 0
  %22 = or i32 %8, %9
  %23 = or i32 %8, %21
  %24 = select i1 %5, i32 16, i32 0
  %25 = or i32 %22, %24
  %26 = or i32 %23, %24
  %27 = and i32 %25, %1
  %28 = and i32 %26, %1
  %29 = zext i32 %27 to i64
  %30 = zext i32 %28 to i64
  %31 = shl i64 %30, 32
  %32 = or i64 %29, %31
  ret i64 %32
}

define i64 @nm_guard_97(double %0, i32 %1) {
  ret i64 0
}

define i64 @nm_guard_98(double %0, i32 %1) {
  %3 = fcmp oge double %0, 0x3F85DC2DDEB84801
  %4 = fcmp ole double %0, 0x3F9C5D02031BA35E
  %5 = and i1 %3, %4
  %6 = zext i1 %5 to i32
  %7 = select i1 %5, i32 2, i32 0
  %8 = or i32 %6, %7
  %9 = select i1 %5, i32 4, i32 0
  %10 = or i32 %8, %9
  %11 = select i1 %5, i32 16, i32 0
  %12 = or i32 %10, %11
  %13 = and i32 %12, %1
  %14 = zext i32 %13 to i64
  %15 = shl i64 %14, 32
  %16 = or i64 %14, %15
  ret i64 %16
}

define i64 @nm_guard_99(double %0, i32 %1) {
  ret i64 0
}

define i64 @nm_guard_100(double %0, i32 %1) {
  %3 = fcmp oge double %0, 0x3F879BF0AA9618C8
  %4 = fcmp ole double %0, 0x3F9E869CFA073512
  %5 = and i1 %3, %4
  %6 = zext i1 %5 to i32
  %7 = select i1 %5, i32 2, i32 0
  %8 = or i32 %6, %7
  %9 = select i1 %5, i32 4, i32 0
  %10 = or i32 %8, %9
  %11 = select i1 %5, i32 16, i32 0
  %12 = or i32 %10, %11
  %13 = and i32 %12, %1
  %14 = zext i32 %13 to i64
  %15 = shl i64 %14, 32
  %16 = or i64 %14, %15
  ret i64 %16
}

define i64 @nm_guard_101(double %0, i32 %1) {
  ret i64 0
}

define i64 @nm_guard_102(double %0, i32 %1) {
  %3 = fcmp oge double %0, 0x3F879BF0AA9618C8
  %4 = fcmp ole double %0, 0x3F9E869CFA073512
  %5 = and i1 %3, %4
  %6 = zext i1 %5 to i32
  %7 = select i1 %5, i32 2, i32 0
  %8 = or i32 %6, %7
  %9 = select i1 %5, i32 4, i32 0
  %10 = or i32 %8, %9
  %11 = select i1 %5, i32 16, i32 0
  %12 = or i32 %10, %11
  %13 = and i32 %12, %1
  %14 = zext i32 %13 to i64
  %15 = shl i64 %14, 32
  %16 = or i64 %14, %15
  ret i64 %16
}

define i64 @nm_guard_103(double %0, i32 %1) {
  ret i64 0
}

define i64 @nm_guard_104(double %0, i32 %1) {
  %3 = fcmp oge double %0, 0x3F8991FC89B56D3E
  %4 = fcmp ole double %0, 0x3F9DEB5D73111DA9
  %5 = and i1 %3, %4
  %6 = zext i1 %5 to i32
  %7 = select i1 %5, i32 2, i32 0
  %8 = or i32 %6, %7
  %9 = select i1 %5, i32 4, i32 0
  %10 = fmul double %0, 0x3FEDB3AE04DEC701
  %11 = fadd double %10, 0x3FAF2AF6EFAC4F68
  %12 = fcmp oge double %11, 0xFFEFFFFFFFFFFFFF
  %13 = fcmp ole double %11, 0x7FEFFFFFFFFFFFFF
  %14 = and i1 %12, %13
  %15 = fcmp ogt double %11, 0.000000e+00
  %16 = select i1 %15, double %11, double 0.000000e+00
  %17 = fadd double %16, 0x3F989924C28701F8
  %18 = fcmp ole double %17, 1.000000e-01
  %19 = and i1 %14, %18
  %20 = and i1 %5, %19
  %21 = select i1 %20, i32 4, i32 0
  %22 = or i32 %8, %9
  %23 = or i32 %8, %21
  %24 = select i1 %5, i32 16, i32 0
  %25 = or i32 %22, %24
  %26 = or i32 %23, %24
  %27 = and i32 %25, %1
  %28 = and i32 %26, %1
  %29 = zext i32 %27 to i64
  %30 = zext i32 %28 to i64
  %31 = shl i64 %30, 32
  %32 = or i64 %29, %31
  ret i64 %32
}

define i64 @nm_guard_105(double %0, i32 %1) {
  ret i64 0
}

define i64 @nm_guard_106(double %0, i32 %1) {
  %3 = fcmp oge double %0, 0x3F8991FC89B56D3E
  %4 = fcmp ole double %0, 0x3F9DEB5D73111DA9
  %5 = and i1 %3, %4
  %6 = zext i1 %5 to i32
  %7 = select i1 %5, i32 2, i32 0
  %8 = or i32 %6, %7
  %9 = select i1 %5, i32 4, i32 0
  %10 = or i32 %8, %9
  %11 = select i1 %5, i32 16, i32 0
  %12 = or i32 %10, %11
  %13 = and i32 %12, %1
  %14 = zext i32 %13 to i64
  %15 = shl i64 %14, 32
  %16 = or i64 %14, %15
  ret i64 %16
}

define i64 @nm_guard_107(double %0, i32 %1) {
  ret i64 0
}

define i64 @nm_guard_108(double %0, i32 %1) {
  %3 = fcmp oge double %0, 0x3F89C177DF13AE09
  %4 = fcmp ole double %0, 0x3FA0623CBAF1DD03
  %5 = and i1 %3, %4
  %6 = zext i1 %5 to i32
  %7 = select i1 %5, i32 2, i32 0
  %8 = or i32 %6, %7
  %9 = select i1 %5, i32 16, i32 0
  %10 = or i32 %8, %9
  %11 = and i32 %10, %1
  %12 = zext i32 %11 to i64
  %13 = shl i64 %12, 32
  %14 = or i64 %12, %13
  ret i64 %14
}

define i64 @nm_guard_109(double %0, i32 %1) {
  ret i64 0
}

define i64 @nm_guard_110(double %0, i32 %1) {
  %3 = fcmp oge double %0, 0x3F89C177DF13AE09
  %4 = fcmp ole double %0, 0x3FA0623CBAF1DD03
  %5 = and i1 %3, %4
  %6 = zext i1 %5 to i32
  %7 = select i1 %5, i32 2, i32 0
  %8 = or i32 %6, %7
  %9 = select i1 %5, i32 4, i32 0
  %10 = or i32 %8, %9
  %11 = select i1 %5, i32 16, i32 0
  %12 = or i32 %10, %11
  %13 = and i32 %12, %1
  %14 = zext i32 %13 to i64
  %15 = shl i64 %14, 32
  %16 = or i64 %14, %15
  ret i64 %16
}

define i64 @nm_guard_111(double %0, i32 %1) {
  ret i64 0
}

!llvm.module.flags = !{!0}

!0 = !{i32 2, !"Debug Info Version", i32 3}
