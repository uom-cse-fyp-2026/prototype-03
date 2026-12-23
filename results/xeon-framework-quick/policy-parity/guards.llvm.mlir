module {
  llvm.func @nm_guard_0(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(16 : i32) : i32
    %1 = llvm.mlir.constant(2 : i32) : i32
    %2 = llvm.mlir.constant(0 : i32) : i32
    %3 = llvm.mlir.constant(32 : i64) : i64
    %4 = llvm.mlir.constant(0.011586560646495459 : f64) : f64
    %5 = llvm.mlir.constant(0.032990932712894709 : f64) : f64
    %6 = llvm.fcmp "oge" %arg0, %4 : f64
    %7 = llvm.fcmp "ole" %arg0, %5 : f64
    %8 = llvm.and %6, %7 : i1
    %9 = llvm.zext %8 : i1 to i32
    %10 = llvm.select %8, %1, %2 : i1, i32
    %11 = llvm.or %9, %10 : i32
    %12 = llvm.select %8, %0, %2 : i1, i32
    %13 = llvm.or %11, %12 : i32
    %14 = llvm.and %13, %arg1 : i32
    %15 = llvm.zext %14 : i32 to i64
    %16 = llvm.shl %15, %3 : i64
    %17 = llvm.or %15, %16 : i64
    llvm.return %17 : i64
  }
  llvm.func @nm_guard_1(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
  llvm.func @nm_guard_2(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(16 : i32) : i32
    %1 = llvm.mlir.constant(4 : i32) : i32
    %2 = llvm.mlir.constant(2 : i32) : i32
    %3 = llvm.mlir.constant(0 : i32) : i32
    %4 = llvm.mlir.constant(32 : i64) : i64
    %5 = llvm.mlir.constant(0.011586560646495459 : f64) : f64
    %6 = llvm.mlir.constant(0.032990932712894709 : f64) : f64
    %7 = llvm.fcmp "oge" %arg0, %5 : f64
    %8 = llvm.fcmp "ole" %arg0, %6 : f64
    %9 = llvm.and %7, %8 : i1
    %10 = llvm.zext %9 : i1 to i32
    %11 = llvm.select %9, %2, %3 : i1, i32
    %12 = llvm.or %10, %11 : i32
    %13 = llvm.select %9, %1, %3 : i1, i32
    %14 = llvm.or %12, %13 : i32
    %15 = llvm.select %9, %0, %3 : i1, i32
    %16 = llvm.or %14, %15 : i32
    %17 = llvm.and %16, %arg1 : i32
    %18 = llvm.zext %17 : i32 to i64
    %19 = llvm.shl %18, %4 : i64
    %20 = llvm.or %18, %19 : i64
    llvm.return %20 : i64
  }
  llvm.func @nm_guard_3(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
  llvm.func @nm_guard_4(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(16 : i32) : i32
    %1 = llvm.mlir.constant(2 : i32) : i32
    %2 = llvm.mlir.constant(0 : i32) : i32
    %3 = llvm.mlir.constant(32 : i64) : i64
    %4 = llvm.mlir.constant(0.017435546096097841 : f64) : f64
    %5 = llvm.mlir.constant(0.032430623764926621 : f64) : f64
    %6 = llvm.fcmp "oge" %arg0, %4 : f64
    %7 = llvm.fcmp "ole" %arg0, %5 : f64
    %8 = llvm.and %6, %7 : i1
    %9 = llvm.zext %8 : i1 to i32
    %10 = llvm.select %8, %1, %2 : i1, i32
    %11 = llvm.or %9, %10 : i32
    %12 = llvm.select %8, %0, %2 : i1, i32
    %13 = llvm.or %11, %12 : i32
    %14 = llvm.and %13, %arg1 : i32
    %15 = llvm.zext %14 : i32 to i64
    %16 = llvm.shl %15, %3 : i64
    %17 = llvm.or %15, %16 : i64
    llvm.return %17 : i64
  }
  llvm.func @nm_guard_5(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
  llvm.func @nm_guard_6(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(16 : i32) : i32
    %1 = llvm.mlir.constant(4 : i32) : i32
    %2 = llvm.mlir.constant(2 : i32) : i32
    %3 = llvm.mlir.constant(0 : i32) : i32
    %4 = llvm.mlir.constant(32 : i64) : i64
    %5 = llvm.mlir.constant(0.017435546096097841 : f64) : f64
    %6 = llvm.mlir.constant(0.032430623764926621 : f64) : f64
    %7 = llvm.fcmp "oge" %arg0, %5 : f64
    %8 = llvm.fcmp "ole" %arg0, %6 : f64
    %9 = llvm.and %7, %8 : i1
    %10 = llvm.zext %9 : i1 to i32
    %11 = llvm.select %9, %2, %3 : i1, i32
    %12 = llvm.or %10, %11 : i32
    %13 = llvm.select %9, %1, %3 : i1, i32
    %14 = llvm.or %12, %13 : i32
    %15 = llvm.select %9, %0, %3 : i1, i32
    %16 = llvm.or %14, %15 : i32
    %17 = llvm.and %16, %arg1 : i32
    %18 = llvm.zext %17 : i32 to i64
    %19 = llvm.shl %18, %4 : i64
    %20 = llvm.or %18, %19 : i64
    llvm.return %20 : i64
  }
  llvm.func @nm_guard_7(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
  llvm.func @nm_guard_8(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(16 : i32) : i32
    %1 = llvm.mlir.constant(2 : i32) : i32
    %2 = llvm.mlir.constant(0 : i32) : i32
    %3 = llvm.mlir.constant(32 : i64) : i64
    %4 = llvm.mlir.constant(0.015759334949491971 : f64) : f64
    %5 = llvm.mlir.constant(0.031641765948068903 : f64) : f64
    %6 = llvm.fcmp "oge" %arg0, %4 : f64
    %7 = llvm.fcmp "ole" %arg0, %5 : f64
    %8 = llvm.and %6, %7 : i1
    %9 = llvm.zext %8 : i1 to i32
    %10 = llvm.select %8, %1, %2 : i1, i32
    %11 = llvm.or %9, %10 : i32
    %12 = llvm.select %8, %0, %2 : i1, i32
    %13 = llvm.or %11, %12 : i32
    %14 = llvm.and %13, %arg1 : i32
    %15 = llvm.zext %14 : i32 to i64
    %16 = llvm.shl %15, %3 : i64
    %17 = llvm.or %15, %16 : i64
    llvm.return %17 : i64
  }
  llvm.func @nm_guard_9(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
  llvm.func @nm_guard_10(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(16 : i32) : i32
    %1 = llvm.mlir.constant(4 : i32) : i32
    %2 = llvm.mlir.constant(2 : i32) : i32
    %3 = llvm.mlir.constant(0 : i32) : i32
    %4 = llvm.mlir.constant(32 : i64) : i64
    %5 = llvm.mlir.constant(0.015759334949491971 : f64) : f64
    %6 = llvm.mlir.constant(0.031641765948068903 : f64) : f64
    %7 = llvm.fcmp "oge" %arg0, %5 : f64
    %8 = llvm.fcmp "ole" %arg0, %6 : f64
    %9 = llvm.and %7, %8 : i1
    %10 = llvm.zext %9 : i1 to i32
    %11 = llvm.select %9, %2, %3 : i1, i32
    %12 = llvm.or %10, %11 : i32
    %13 = llvm.select %9, %1, %3 : i1, i32
    %14 = llvm.or %12, %13 : i32
    %15 = llvm.select %9, %0, %3 : i1, i32
    %16 = llvm.or %14, %15 : i32
    %17 = llvm.and %16, %arg1 : i32
    %18 = llvm.zext %17 : i32 to i64
    %19 = llvm.shl %18, %4 : i64
    %20 = llvm.or %18, %19 : i64
    llvm.return %20 : i64
  }
  llvm.func @nm_guard_11(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
  llvm.func @nm_guard_12(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(16 : i32) : i32
    %1 = llvm.mlir.constant(2 : i32) : i32
    %2 = llvm.mlir.constant(0 : i32) : i32
    %3 = llvm.mlir.constant(32 : i64) : i64
    %4 = llvm.mlir.constant(0.014919130920812689 : f64) : f64
    %5 = llvm.mlir.constant(0.030924908967576707 : f64) : f64
    %6 = llvm.fcmp "oge" %arg0, %4 : f64
    %7 = llvm.fcmp "ole" %arg0, %5 : f64
    %8 = llvm.and %6, %7 : i1
    %9 = llvm.zext %8 : i1 to i32
    %10 = llvm.select %8, %1, %2 : i1, i32
    %11 = llvm.or %9, %10 : i32
    %12 = llvm.select %8, %0, %2 : i1, i32
    %13 = llvm.or %11, %12 : i32
    %14 = llvm.and %13, %arg1 : i32
    %15 = llvm.zext %14 : i32 to i64
    %16 = llvm.shl %15, %3 : i64
    %17 = llvm.or %15, %16 : i64
    llvm.return %17 : i64
  }
  llvm.func @nm_guard_13(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
  llvm.func @nm_guard_14(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(16 : i32) : i32
    %1 = llvm.mlir.constant(4 : i32) : i32
    %2 = llvm.mlir.constant(2 : i32) : i32
    %3 = llvm.mlir.constant(0 : i32) : i32
    %4 = llvm.mlir.constant(32 : i64) : i64
    %5 = llvm.mlir.constant(0.014919130920812689 : f64) : f64
    %6 = llvm.mlir.constant(0.030924908967576707 : f64) : f64
    %7 = llvm.fcmp "oge" %arg0, %5 : f64
    %8 = llvm.fcmp "ole" %arg0, %6 : f64
    %9 = llvm.and %7, %8 : i1
    %10 = llvm.zext %9 : i1 to i32
    %11 = llvm.select %9, %2, %3 : i1, i32
    %12 = llvm.or %10, %11 : i32
    %13 = llvm.select %9, %1, %3 : i1, i32
    %14 = llvm.or %12, %13 : i32
    %15 = llvm.select %9, %0, %3 : i1, i32
    %16 = llvm.or %14, %15 : i32
    %17 = llvm.and %16, %arg1 : i32
    %18 = llvm.zext %17 : i32 to i64
    %19 = llvm.shl %18, %4 : i64
    %20 = llvm.or %18, %19 : i64
    llvm.return %20 : i64
  }
  llvm.func @nm_guard_15(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
  llvm.func @nm_guard_16(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(16 : i32) : i32
    %1 = llvm.mlir.constant(2 : i32) : i32
    %2 = llvm.mlir.constant(0 : i32) : i32
    %3 = llvm.mlir.constant(32 : i64) : i64
    %4 = llvm.mlir.constant(0.015588180004322933 : f64) : f64
    %5 = llvm.mlir.constant(0.031403337766053439 : f64) : f64
    %6 = llvm.fcmp "oge" %arg0, %4 : f64
    %7 = llvm.fcmp "ole" %arg0, %5 : f64
    %8 = llvm.and %6, %7 : i1
    %9 = llvm.zext %8 : i1 to i32
    %10 = llvm.select %8, %1, %2 : i1, i32
    %11 = llvm.or %9, %10 : i32
    %12 = llvm.select %8, %0, %2 : i1, i32
    %13 = llvm.or %11, %12 : i32
    %14 = llvm.and %13, %arg1 : i32
    %15 = llvm.zext %14 : i32 to i64
    %16 = llvm.shl %15, %3 : i64
    %17 = llvm.or %15, %16 : i64
    llvm.return %17 : i64
  }
  llvm.func @nm_guard_17(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
  llvm.func @nm_guard_18(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(16 : i32) : i32
    %1 = llvm.mlir.constant(4 : i32) : i32
    %2 = llvm.mlir.constant(2 : i32) : i32
    %3 = llvm.mlir.constant(0 : i32) : i32
    %4 = llvm.mlir.constant(32 : i64) : i64
    %5 = llvm.mlir.constant(0.015588180004322933 : f64) : f64
    %6 = llvm.mlir.constant(0.031403337766053439 : f64) : f64
    %7 = llvm.fcmp "oge" %arg0, %5 : f64
    %8 = llvm.fcmp "ole" %arg0, %6 : f64
    %9 = llvm.and %7, %8 : i1
    %10 = llvm.zext %9 : i1 to i32
    %11 = llvm.select %9, %2, %3 : i1, i32
    %12 = llvm.or %10, %11 : i32
    %13 = llvm.select %9, %1, %3 : i1, i32
    %14 = llvm.or %12, %13 : i32
    %15 = llvm.select %9, %0, %3 : i1, i32
    %16 = llvm.or %14, %15 : i32
    %17 = llvm.and %16, %arg1 : i32
    %18 = llvm.zext %17 : i32 to i64
    %19 = llvm.shl %18, %4 : i64
    %20 = llvm.or %18, %19 : i64
    llvm.return %20 : i64
  }
  llvm.func @nm_guard_19(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
  llvm.func @nm_guard_20(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(16 : i32) : i32
    %1 = llvm.mlir.constant(2 : i32) : i32
    %2 = llvm.mlir.constant(0 : i32) : i32
    %3 = llvm.mlir.constant(32 : i64) : i64
    %4 = llvm.mlir.constant(0.013020274926354544 : f64) : f64
    %5 = llvm.mlir.constant(0.032046851631424456 : f64) : f64
    %6 = llvm.fcmp "oge" %arg0, %4 : f64
    %7 = llvm.fcmp "ole" %arg0, %5 : f64
    %8 = llvm.and %6, %7 : i1
    %9 = llvm.zext %8 : i1 to i32
    %10 = llvm.select %8, %1, %2 : i1, i32
    %11 = llvm.or %9, %10 : i32
    %12 = llvm.select %8, %0, %2 : i1, i32
    %13 = llvm.or %11, %12 : i32
    %14 = llvm.and %13, %arg1 : i32
    %15 = llvm.zext %14 : i32 to i64
    %16 = llvm.shl %15, %3 : i64
    %17 = llvm.or %15, %16 : i64
    llvm.return %17 : i64
  }
  llvm.func @nm_guard_21(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
  llvm.func @nm_guard_22(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(16 : i32) : i32
    %1 = llvm.mlir.constant(4 : i32) : i32
    %2 = llvm.mlir.constant(2 : i32) : i32
    %3 = llvm.mlir.constant(0 : i32) : i32
    %4 = llvm.mlir.constant(32 : i64) : i64
    %5 = llvm.mlir.constant(0.013020274926354544 : f64) : f64
    %6 = llvm.mlir.constant(0.032046851631424456 : f64) : f64
    %7 = llvm.fcmp "oge" %arg0, %5 : f64
    %8 = llvm.fcmp "ole" %arg0, %6 : f64
    %9 = llvm.and %7, %8 : i1
    %10 = llvm.zext %9 : i1 to i32
    %11 = llvm.select %9, %2, %3 : i1, i32
    %12 = llvm.or %10, %11 : i32
    %13 = llvm.select %9, %1, %3 : i1, i32
    %14 = llvm.or %12, %13 : i32
    %15 = llvm.select %9, %0, %3 : i1, i32
    %16 = llvm.or %14, %15 : i32
    %17 = llvm.and %16, %arg1 : i32
    %18 = llvm.zext %17 : i32 to i64
    %19 = llvm.shl %18, %4 : i64
    %20 = llvm.or %18, %19 : i64
    llvm.return %20 : i64
  }
  llvm.func @nm_guard_23(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
  llvm.func @nm_guard_24(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(16 : i32) : i32
    %1 = llvm.mlir.constant(2 : i32) : i32
    %2 = llvm.mlir.constant(0 : i32) : i32
    %3 = llvm.mlir.constant(32 : i64) : i64
    %4 = llvm.mlir.constant(0.013695080233092193 : f64) : f64
    %5 = llvm.mlir.constant(0.031389556168807536 : f64) : f64
    %6 = llvm.fcmp "oge" %arg0, %4 : f64
    %7 = llvm.fcmp "ole" %arg0, %5 : f64
    %8 = llvm.and %6, %7 : i1
    %9 = llvm.zext %8 : i1 to i32
    %10 = llvm.select %8, %1, %2 : i1, i32
    %11 = llvm.or %9, %10 : i32
    %12 = llvm.select %8, %0, %2 : i1, i32
    %13 = llvm.or %11, %12 : i32
    %14 = llvm.and %13, %arg1 : i32
    %15 = llvm.zext %14 : i32 to i64
    %16 = llvm.shl %15, %3 : i64
    %17 = llvm.or %15, %16 : i64
    llvm.return %17 : i64
  }
  llvm.func @nm_guard_25(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
  llvm.func @nm_guard_26(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(16 : i32) : i32
    %1 = llvm.mlir.constant(4 : i32) : i32
    %2 = llvm.mlir.constant(2 : i32) : i32
    %3 = llvm.mlir.constant(0 : i32) : i32
    %4 = llvm.mlir.constant(32 : i64) : i64
    %5 = llvm.mlir.constant(0.013695080233092193 : f64) : f64
    %6 = llvm.mlir.constant(0.031389556168807536 : f64) : f64
    %7 = llvm.fcmp "oge" %arg0, %5 : f64
    %8 = llvm.fcmp "ole" %arg0, %6 : f64
    %9 = llvm.and %7, %8 : i1
    %10 = llvm.zext %9 : i1 to i32
    %11 = llvm.select %9, %2, %3 : i1, i32
    %12 = llvm.or %10, %11 : i32
    %13 = llvm.select %9, %1, %3 : i1, i32
    %14 = llvm.or %12, %13 : i32
    %15 = llvm.select %9, %0, %3 : i1, i32
    %16 = llvm.or %14, %15 : i32
    %17 = llvm.and %16, %arg1 : i32
    %18 = llvm.zext %17 : i32 to i64
    %19 = llvm.shl %18, %4 : i64
    %20 = llvm.or %18, %19 : i64
    llvm.return %20 : i64
  }
  llvm.func @nm_guard_27(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
  llvm.func @nm_guard_28(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(16 : i32) : i32
    %1 = llvm.mlir.constant(2 : i32) : i32
    %2 = llvm.mlir.constant(0 : i32) : i32
    %3 = llvm.mlir.constant(32 : i64) : i64
    %4 = llvm.mlir.constant(0.014744570674390728 : f64) : f64
    %5 = llvm.mlir.constant(0.031444305390305641 : f64) : f64
    %6 = llvm.fcmp "oge" %arg0, %4 : f64
    %7 = llvm.fcmp "ole" %arg0, %5 : f64
    %8 = llvm.and %6, %7 : i1
    %9 = llvm.zext %8 : i1 to i32
    %10 = llvm.select %8, %1, %2 : i1, i32
    %11 = llvm.or %9, %10 : i32
    %12 = llvm.select %8, %0, %2 : i1, i32
    %13 = llvm.or %11, %12 : i32
    %14 = llvm.and %13, %arg1 : i32
    %15 = llvm.zext %14 : i32 to i64
    %16 = llvm.shl %15, %3 : i64
    %17 = llvm.or %15, %16 : i64
    llvm.return %17 : i64
  }
  llvm.func @nm_guard_29(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
  llvm.func @nm_guard_30(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(16 : i32) : i32
    %1 = llvm.mlir.constant(4 : i32) : i32
    %2 = llvm.mlir.constant(2 : i32) : i32
    %3 = llvm.mlir.constant(0 : i32) : i32
    %4 = llvm.mlir.constant(32 : i64) : i64
    %5 = llvm.mlir.constant(0.014744570674390728 : f64) : f64
    %6 = llvm.mlir.constant(0.031444305390305641 : f64) : f64
    %7 = llvm.fcmp "oge" %arg0, %5 : f64
    %8 = llvm.fcmp "ole" %arg0, %6 : f64
    %9 = llvm.and %7, %8 : i1
    %10 = llvm.zext %9 : i1 to i32
    %11 = llvm.select %9, %2, %3 : i1, i32
    %12 = llvm.or %10, %11 : i32
    %13 = llvm.select %9, %1, %3 : i1, i32
    %14 = llvm.or %12, %13 : i32
    %15 = llvm.select %9, %0, %3 : i1, i32
    %16 = llvm.or %14, %15 : i32
    %17 = llvm.and %16, %arg1 : i32
    %18 = llvm.zext %17 : i32 to i64
    %19 = llvm.shl %18, %4 : i64
    %20 = llvm.or %18, %19 : i64
    llvm.return %20 : i64
  }
  llvm.func @nm_guard_31(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
  llvm.func @nm_guard_32(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(16 : i32) : i32
    %1 = llvm.mlir.constant(2 : i32) : i32
    %2 = llvm.mlir.constant(0 : i32) : i32
    %3 = llvm.mlir.constant(32 : i64) : i64
    %4 = llvm.mlir.constant(0.014617066623230691 : f64) : f64
    %5 = llvm.mlir.constant(0.031163137802059333 : f64) : f64
    %6 = llvm.fcmp "oge" %arg0, %4 : f64
    %7 = llvm.fcmp "ole" %arg0, %5 : f64
    %8 = llvm.and %6, %7 : i1
    %9 = llvm.zext %8 : i1 to i32
    %10 = llvm.select %8, %1, %2 : i1, i32
    %11 = llvm.or %9, %10 : i32
    %12 = llvm.select %8, %0, %2 : i1, i32
    %13 = llvm.or %11, %12 : i32
    %14 = llvm.and %13, %arg1 : i32
    %15 = llvm.zext %14 : i32 to i64
    %16 = llvm.shl %15, %3 : i64
    %17 = llvm.or %15, %16 : i64
    llvm.return %17 : i64
  }
  llvm.func @nm_guard_33(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
  llvm.func @nm_guard_34(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(16 : i32) : i32
    %1 = llvm.mlir.constant(4 : i32) : i32
    %2 = llvm.mlir.constant(2 : i32) : i32
    %3 = llvm.mlir.constant(0 : i32) : i32
    %4 = llvm.mlir.constant(32 : i64) : i64
    %5 = llvm.mlir.constant(0.014617066623230691 : f64) : f64
    %6 = llvm.mlir.constant(0.031163137802059333 : f64) : f64
    %7 = llvm.fcmp "oge" %arg0, %5 : f64
    %8 = llvm.fcmp "ole" %arg0, %6 : f64
    %9 = llvm.and %7, %8 : i1
    %10 = llvm.zext %9 : i1 to i32
    %11 = llvm.select %9, %2, %3 : i1, i32
    %12 = llvm.or %10, %11 : i32
    %13 = llvm.select %9, %1, %3 : i1, i32
    %14 = llvm.or %12, %13 : i32
    %15 = llvm.select %9, %0, %3 : i1, i32
    %16 = llvm.or %14, %15 : i32
    %17 = llvm.and %16, %arg1 : i32
    %18 = llvm.zext %17 : i32 to i64
    %19 = llvm.shl %18, %4 : i64
    %20 = llvm.or %18, %19 : i64
    llvm.return %20 : i64
  }
  llvm.func @nm_guard_35(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
  llvm.func @nm_guard_36(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(16 : i32) : i32
    %1 = llvm.mlir.constant(2 : i32) : i32
    %2 = llvm.mlir.constant(0 : i32) : i32
    %3 = llvm.mlir.constant(32 : i64) : i64
    %4 = llvm.mlir.constant(0.01424849535361444 : f64) : f64
    %5 = llvm.mlir.constant(0.031290670901401273 : f64) : f64
    %6 = llvm.fcmp "oge" %arg0, %4 : f64
    %7 = llvm.fcmp "ole" %arg0, %5 : f64
    %8 = llvm.and %6, %7 : i1
    %9 = llvm.zext %8 : i1 to i32
    %10 = llvm.select %8, %1, %2 : i1, i32
    %11 = llvm.or %9, %10 : i32
    %12 = llvm.select %8, %0, %2 : i1, i32
    %13 = llvm.or %11, %12 : i32
    %14 = llvm.and %13, %arg1 : i32
    %15 = llvm.zext %14 : i32 to i64
    %16 = llvm.shl %15, %3 : i64
    %17 = llvm.or %15, %16 : i64
    llvm.return %17 : i64
  }
  llvm.func @nm_guard_37(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
  llvm.func @nm_guard_38(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(16 : i32) : i32
    %1 = llvm.mlir.constant(4 : i32) : i32
    %2 = llvm.mlir.constant(2 : i32) : i32
    %3 = llvm.mlir.constant(0 : i32) : i32
    %4 = llvm.mlir.constant(32 : i64) : i64
    %5 = llvm.mlir.constant(0.01424849535361444 : f64) : f64
    %6 = llvm.mlir.constant(0.031290670901401273 : f64) : f64
    %7 = llvm.fcmp "oge" %arg0, %5 : f64
    %8 = llvm.fcmp "ole" %arg0, %6 : f64
    %9 = llvm.and %7, %8 : i1
    %10 = llvm.zext %9 : i1 to i32
    %11 = llvm.select %9, %2, %3 : i1, i32
    %12 = llvm.or %10, %11 : i32
    %13 = llvm.select %9, %1, %3 : i1, i32
    %14 = llvm.or %12, %13 : i32
    %15 = llvm.select %9, %0, %3 : i1, i32
    %16 = llvm.or %14, %15 : i32
    %17 = llvm.and %16, %arg1 : i32
    %18 = llvm.zext %17 : i32 to i64
    %19 = llvm.shl %18, %4 : i64
    %20 = llvm.or %18, %19 : i64
    llvm.return %20 : i64
  }
  llvm.func @nm_guard_39(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
  llvm.func @nm_guard_40(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(16 : i32) : i32
    %1 = llvm.mlir.constant(4 : i32) : i32
    %2 = llvm.mlir.constant(0.019481931133785046 : f64) : f64
    %3 = llvm.mlir.constant(0.077641646201016615 : f64) : f64
    %4 = llvm.mlir.constant(0.19535886393811253 : f64) : f64
    %5 = llvm.mlir.constant(2 : i32) : i32
    %6 = llvm.mlir.constant(0 : i32) : i32
    %7 = llvm.mlir.constant(0.000000e+00 : f64) : f64
    %8 = llvm.mlir.constant(1.7976931348623157E+308 : f64) : f64
    %9 = llvm.mlir.constant(-1.7976931348623157E+308 : f64) : f64
    %10 = llvm.mlir.constant(1.000000e-01 : f64) : f64
    %11 = llvm.mlir.constant(32 : i64) : i64
    %12 = llvm.mlir.constant(0.014217818229813063 : f64) : f64
    %13 = llvm.mlir.constant(0.031407121066063741 : f64) : f64
    %14 = llvm.fcmp "oge" %arg0, %12 : f64
    %15 = llvm.fcmp "ole" %arg0, %13 : f64
    %16 = llvm.and %14, %15 : i1
    %17 = llvm.zext %16 : i1 to i32
    %18 = llvm.select %16, %5, %6 : i1, i32
    %19 = llvm.or %17, %18 : i32
    %20 = llvm.select %16, %1, %6 : i1, i32
    %21 = llvm.fmul %arg0, %4 : f64
    %22 = llvm.fadd %21, %3 : f64
    %23 = llvm.fcmp "oge" %22, %9 : f64
    %24 = llvm.fcmp "ole" %22, %8 : f64
    %25 = llvm.and %23, %24 : i1
    %26 = llvm.fcmp "ogt" %22, %7 : f64
    %27 = llvm.select %26, %22, %7 : i1, f64
    %28 = llvm.fadd %27, %2 : f64
    %29 = llvm.fcmp "ole" %28, %10 : f64
    %30 = llvm.and %25, %29 : i1
    %31 = llvm.and %16, %30 : i1
    %32 = llvm.select %31, %1, %6 : i1, i32
    %33 = llvm.or %19, %20 : i32
    %34 = llvm.or %19, %32 : i32
    %35 = llvm.select %16, %0, %6 : i1, i32
    %36 = llvm.or %33, %35 : i32
    %37 = llvm.or %34, %35 : i32
    %38 = llvm.and %36, %arg1 : i32
    %39 = llvm.and %37, %arg1 : i32
    %40 = llvm.zext %38 : i32 to i64
    %41 = llvm.zext %39 : i32 to i64
    %42 = llvm.shl %41, %11 : i64
    %43 = llvm.or %40, %42 : i64
    llvm.return %43 : i64
  }
  llvm.func @nm_guard_41(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
  llvm.func @nm_guard_42(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(16 : i32) : i32
    %1 = llvm.mlir.constant(4 : i32) : i32
    %2 = llvm.mlir.constant(2 : i32) : i32
    %3 = llvm.mlir.constant(0 : i32) : i32
    %4 = llvm.mlir.constant(32 : i64) : i64
    %5 = llvm.mlir.constant(0.014217818229813063 : f64) : f64
    %6 = llvm.mlir.constant(0.031407121066063741 : f64) : f64
    %7 = llvm.fcmp "oge" %arg0, %5 : f64
    %8 = llvm.fcmp "ole" %arg0, %6 : f64
    %9 = llvm.and %7, %8 : i1
    %10 = llvm.zext %9 : i1 to i32
    %11 = llvm.select %9, %2, %3 : i1, i32
    %12 = llvm.or %10, %11 : i32
    %13 = llvm.select %9, %1, %3 : i1, i32
    %14 = llvm.or %12, %13 : i32
    %15 = llvm.select %9, %0, %3 : i1, i32
    %16 = llvm.or %14, %15 : i32
    %17 = llvm.and %16, %arg1 : i32
    %18 = llvm.zext %17 : i32 to i64
    %19 = llvm.shl %18, %4 : i64
    %20 = llvm.or %18, %19 : i64
    llvm.return %20 : i64
  }
  llvm.func @nm_guard_43(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
  llvm.func @nm_guard_44(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(16 : i32) : i32
    %1 = llvm.mlir.constant(2 : i32) : i32
    %2 = llvm.mlir.constant(0 : i32) : i32
    %3 = llvm.mlir.constant(32 : i64) : i64
    %4 = llvm.mlir.constant(0.011941747153253739 : f64) : f64
    %5 = llvm.mlir.constant(0.031537360727979039 : f64) : f64
    %6 = llvm.fcmp "oge" %arg0, %4 : f64
    %7 = llvm.fcmp "ole" %arg0, %5 : f64
    %8 = llvm.and %6, %7 : i1
    %9 = llvm.zext %8 : i1 to i32
    %10 = llvm.select %8, %1, %2 : i1, i32
    %11 = llvm.or %9, %10 : i32
    %12 = llvm.select %8, %0, %2 : i1, i32
    %13 = llvm.or %11, %12 : i32
    %14 = llvm.and %13, %arg1 : i32
    %15 = llvm.zext %14 : i32 to i64
    %16 = llvm.shl %15, %3 : i64
    %17 = llvm.or %15, %16 : i64
    llvm.return %17 : i64
  }
  llvm.func @nm_guard_45(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
  llvm.func @nm_guard_46(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(16 : i32) : i32
    %1 = llvm.mlir.constant(4 : i32) : i32
    %2 = llvm.mlir.constant(2 : i32) : i32
    %3 = llvm.mlir.constant(0 : i32) : i32
    %4 = llvm.mlir.constant(32 : i64) : i64
    %5 = llvm.mlir.constant(0.011941747153253739 : f64) : f64
    %6 = llvm.mlir.constant(0.031537360727979039 : f64) : f64
    %7 = llvm.fcmp "oge" %arg0, %5 : f64
    %8 = llvm.fcmp "ole" %arg0, %6 : f64
    %9 = llvm.and %7, %8 : i1
    %10 = llvm.zext %9 : i1 to i32
    %11 = llvm.select %9, %2, %3 : i1, i32
    %12 = llvm.or %10, %11 : i32
    %13 = llvm.select %9, %1, %3 : i1, i32
    %14 = llvm.or %12, %13 : i32
    %15 = llvm.select %9, %0, %3 : i1, i32
    %16 = llvm.or %14, %15 : i32
    %17 = llvm.and %16, %arg1 : i32
    %18 = llvm.zext %17 : i32 to i64
    %19 = llvm.shl %18, %4 : i64
    %20 = llvm.or %18, %19 : i64
    llvm.return %20 : i64
  }
  llvm.func @nm_guard_47(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
  llvm.func @nm_guard_48(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(16 : i32) : i32
    %1 = llvm.mlir.constant(2 : i32) : i32
    %2 = llvm.mlir.constant(0 : i32) : i32
    %3 = llvm.mlir.constant(32 : i64) : i64
    %4 = llvm.mlir.constant(0.011172306639397167 : f64) : f64
    %5 = llvm.mlir.constant(0.031280810309202288 : f64) : f64
    %6 = llvm.fcmp "oge" %arg0, %4 : f64
    %7 = llvm.fcmp "ole" %arg0, %5 : f64
    %8 = llvm.and %6, %7 : i1
    %9 = llvm.zext %8 : i1 to i32
    %10 = llvm.select %8, %1, %2 : i1, i32
    %11 = llvm.or %9, %10 : i32
    %12 = llvm.select %8, %0, %2 : i1, i32
    %13 = llvm.or %11, %12 : i32
    %14 = llvm.and %13, %arg1 : i32
    %15 = llvm.zext %14 : i32 to i64
    %16 = llvm.shl %15, %3 : i64
    %17 = llvm.or %15, %16 : i64
    llvm.return %17 : i64
  }
  llvm.func @nm_guard_49(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
  llvm.func @nm_guard_50(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(16 : i32) : i32
    %1 = llvm.mlir.constant(4 : i32) : i32
    %2 = llvm.mlir.constant(0.032736202749925156 : f64) : f64
    %3 = llvm.mlir.constant(0.059683223531057886 : f64) : f64
    %4 = llvm.mlir.constant(0.31502929540585228 : f64) : f64
    %5 = llvm.mlir.constant(2 : i32) : i32
    %6 = llvm.mlir.constant(0 : i32) : i32
    %7 = llvm.mlir.constant(0.000000e+00 : f64) : f64
    %8 = llvm.mlir.constant(1.7976931348623157E+308 : f64) : f64
    %9 = llvm.mlir.constant(-1.7976931348623157E+308 : f64) : f64
    %10 = llvm.mlir.constant(1.000000e-01 : f64) : f64
    %11 = llvm.mlir.constant(32 : i64) : i64
    %12 = llvm.mlir.constant(0.011172306639397167 : f64) : f64
    %13 = llvm.mlir.constant(0.031280810309202288 : f64) : f64
    %14 = llvm.fcmp "oge" %arg0, %12 : f64
    %15 = llvm.fcmp "ole" %arg0, %13 : f64
    %16 = llvm.and %14, %15 : i1
    %17 = llvm.zext %16 : i1 to i32
    %18 = llvm.select %16, %5, %6 : i1, i32
    %19 = llvm.or %17, %18 : i32
    %20 = llvm.select %16, %1, %6 : i1, i32
    %21 = llvm.fmul %arg0, %4 : f64
    %22 = llvm.fadd %21, %3 : f64
    %23 = llvm.fcmp "oge" %22, %9 : f64
    %24 = llvm.fcmp "ole" %22, %8 : f64
    %25 = llvm.and %23, %24 : i1
    %26 = llvm.fcmp "ogt" %22, %7 : f64
    %27 = llvm.select %26, %22, %7 : i1, f64
    %28 = llvm.fadd %27, %2 : f64
    %29 = llvm.fcmp "ole" %28, %10 : f64
    %30 = llvm.and %25, %29 : i1
    %31 = llvm.and %16, %30 : i1
    %32 = llvm.select %31, %1, %6 : i1, i32
    %33 = llvm.or %19, %20 : i32
    %34 = llvm.or %19, %32 : i32
    %35 = llvm.select %16, %0, %6 : i1, i32
    %36 = llvm.or %33, %35 : i32
    %37 = llvm.or %34, %35 : i32
    %38 = llvm.and %36, %arg1 : i32
    %39 = llvm.and %37, %arg1 : i32
    %40 = llvm.zext %38 : i32 to i64
    %41 = llvm.zext %39 : i32 to i64
    %42 = llvm.shl %41, %11 : i64
    %43 = llvm.or %40, %42 : i64
    llvm.return %43 : i64
  }
  llvm.func @nm_guard_51(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
  llvm.func @nm_guard_52(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(16 : i32) : i32
    %1 = llvm.mlir.constant(2 : i32) : i32
    %2 = llvm.mlir.constant(0 : i32) : i32
    %3 = llvm.mlir.constant(32 : i64) : i64
    %4 = llvm.mlir.constant(0.010507754565868886 : f64) : f64
    %5 = llvm.mlir.constant(0.031212548453701961 : f64) : f64
    %6 = llvm.fcmp "oge" %arg0, %4 : f64
    %7 = llvm.fcmp "ole" %arg0, %5 : f64
    %8 = llvm.and %6, %7 : i1
    %9 = llvm.zext %8 : i1 to i32
    %10 = llvm.select %8, %1, %2 : i1, i32
    %11 = llvm.or %9, %10 : i32
    %12 = llvm.select %8, %0, %2 : i1, i32
    %13 = llvm.or %11, %12 : i32
    %14 = llvm.and %13, %arg1 : i32
    %15 = llvm.zext %14 : i32 to i64
    %16 = llvm.shl %15, %3 : i64
    %17 = llvm.or %15, %16 : i64
    llvm.return %17 : i64
  }
  llvm.func @nm_guard_53(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
  llvm.func @nm_guard_54(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(16 : i32) : i32
    %1 = llvm.mlir.constant(2 : i32) : i32
    %2 = llvm.mlir.constant(0 : i32) : i32
    %3 = llvm.mlir.constant(32 : i64) : i64
    %4 = llvm.mlir.constant(0.010507754565868886 : f64) : f64
    %5 = llvm.mlir.constant(0.031212548453701961 : f64) : f64
    %6 = llvm.fcmp "oge" %arg0, %4 : f64
    %7 = llvm.fcmp "ole" %arg0, %5 : f64
    %8 = llvm.and %6, %7 : i1
    %9 = llvm.zext %8 : i1 to i32
    %10 = llvm.select %8, %1, %2 : i1, i32
    %11 = llvm.or %9, %10 : i32
    %12 = llvm.select %8, %0, %2 : i1, i32
    %13 = llvm.or %11, %12 : i32
    %14 = llvm.and %13, %arg1 : i32
    %15 = llvm.zext %14 : i32 to i64
    %16 = llvm.shl %15, %3 : i64
    %17 = llvm.or %15, %16 : i64
    llvm.return %17 : i64
  }
  llvm.func @nm_guard_55(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
  llvm.func @nm_guard_56(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(16 : i32) : i32
    %1 = llvm.mlir.constant(4 : i32) : i32
    %2 = llvm.mlir.constant(2 : i32) : i32
    %3 = llvm.mlir.constant(0 : i32) : i32
    %4 = llvm.mlir.constant(32 : i64) : i64
    %5 = llvm.mlir.constant(0.012767305647779739 : f64) : f64
    %6 = llvm.mlir.constant(0.031541451533018593 : f64) : f64
    %7 = llvm.fcmp "oge" %arg0, %5 : f64
    %8 = llvm.fcmp "ole" %arg0, %6 : f64
    %9 = llvm.and %7, %8 : i1
    %10 = llvm.zext %9 : i1 to i32
    %11 = llvm.select %9, %2, %3 : i1, i32
    %12 = llvm.or %10, %11 : i32
    %13 = llvm.select %9, %1, %3 : i1, i32
    %14 = llvm.or %12, %13 : i32
    %15 = llvm.select %9, %0, %3 : i1, i32
    %16 = llvm.or %14, %15 : i32
    %17 = llvm.and %16, %arg1 : i32
    %18 = llvm.zext %17 : i32 to i64
    %19 = llvm.shl %18, %4 : i64
    %20 = llvm.or %18, %19 : i64
    llvm.return %20 : i64
  }
  llvm.func @nm_guard_57(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
  llvm.func @nm_guard_58(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(16 : i32) : i32
    %1 = llvm.mlir.constant(4 : i32) : i32
    %2 = llvm.mlir.constant(2 : i32) : i32
    %3 = llvm.mlir.constant(0 : i32) : i32
    %4 = llvm.mlir.constant(32 : i64) : i64
    %5 = llvm.mlir.constant(0.012767305647779739 : f64) : f64
    %6 = llvm.mlir.constant(0.031541451533018593 : f64) : f64
    %7 = llvm.fcmp "oge" %arg0, %5 : f64
    %8 = llvm.fcmp "ole" %arg0, %6 : f64
    %9 = llvm.and %7, %8 : i1
    %10 = llvm.zext %9 : i1 to i32
    %11 = llvm.select %9, %2, %3 : i1, i32
    %12 = llvm.or %10, %11 : i32
    %13 = llvm.select %9, %1, %3 : i1, i32
    %14 = llvm.or %12, %13 : i32
    %15 = llvm.select %9, %0, %3 : i1, i32
    %16 = llvm.or %14, %15 : i32
    %17 = llvm.and %16, %arg1 : i32
    %18 = llvm.zext %17 : i32 to i64
    %19 = llvm.shl %18, %4 : i64
    %20 = llvm.or %18, %19 : i64
    llvm.return %20 : i64
  }
  llvm.func @nm_guard_59(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
  llvm.func @nm_guard_60(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(16 : i32) : i32
    %1 = llvm.mlir.constant(4 : i32) : i32
    %2 = llvm.mlir.constant(2 : i32) : i32
    %3 = llvm.mlir.constant(0 : i32) : i32
    %4 = llvm.mlir.constant(32 : i64) : i64
    %5 = llvm.mlir.constant(0.011645530291097323 : f64) : f64
    %6 = llvm.mlir.constant(0.030660936952704974 : f64) : f64
    %7 = llvm.fcmp "oge" %arg0, %5 : f64
    %8 = llvm.fcmp "ole" %arg0, %6 : f64
    %9 = llvm.and %7, %8 : i1
    %10 = llvm.zext %9 : i1 to i32
    %11 = llvm.select %9, %2, %3 : i1, i32
    %12 = llvm.or %10, %11 : i32
    %13 = llvm.select %9, %1, %3 : i1, i32
    %14 = llvm.or %12, %13 : i32
    %15 = llvm.select %9, %0, %3 : i1, i32
    %16 = llvm.or %14, %15 : i32
    %17 = llvm.and %16, %arg1 : i32
    %18 = llvm.zext %17 : i32 to i64
    %19 = llvm.shl %18, %4 : i64
    %20 = llvm.or %18, %19 : i64
    llvm.return %20 : i64
  }
  llvm.func @nm_guard_61(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
  llvm.func @nm_guard_62(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(16 : i32) : i32
    %1 = llvm.mlir.constant(4 : i32) : i32
    %2 = llvm.mlir.constant(2 : i32) : i32
    %3 = llvm.mlir.constant(0 : i32) : i32
    %4 = llvm.mlir.constant(32 : i64) : i64
    %5 = llvm.mlir.constant(0.011645530291097323 : f64) : f64
    %6 = llvm.mlir.constant(0.030660936952704974 : f64) : f64
    %7 = llvm.fcmp "oge" %arg0, %5 : f64
    %8 = llvm.fcmp "ole" %arg0, %6 : f64
    %9 = llvm.and %7, %8 : i1
    %10 = llvm.zext %9 : i1 to i32
    %11 = llvm.select %9, %2, %3 : i1, i32
    %12 = llvm.or %10, %11 : i32
    %13 = llvm.select %9, %1, %3 : i1, i32
    %14 = llvm.or %12, %13 : i32
    %15 = llvm.select %9, %0, %3 : i1, i32
    %16 = llvm.or %14, %15 : i32
    %17 = llvm.and %16, %arg1 : i32
    %18 = llvm.zext %17 : i32 to i64
    %19 = llvm.shl %18, %4 : i64
    %20 = llvm.or %18, %19 : i64
    llvm.return %20 : i64
  }
  llvm.func @nm_guard_63(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
  llvm.func @nm_guard_64(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(16 : i32) : i32
    %1 = llvm.mlir.constant(4 : i32) : i32
    %2 = llvm.mlir.constant(2 : i32) : i32
    %3 = llvm.mlir.constant(0 : i32) : i32
    %4 = llvm.mlir.constant(32 : i64) : i64
    %5 = llvm.mlir.constant(0.011287451128106699 : f64) : f64
    %6 = llvm.mlir.constant(0.030314612970565757 : f64) : f64
    %7 = llvm.fcmp "oge" %arg0, %5 : f64
    %8 = llvm.fcmp "ole" %arg0, %6 : f64
    %9 = llvm.and %7, %8 : i1
    %10 = llvm.zext %9 : i1 to i32
    %11 = llvm.select %9, %2, %3 : i1, i32
    %12 = llvm.or %10, %11 : i32
    %13 = llvm.select %9, %1, %3 : i1, i32
    %14 = llvm.or %12, %13 : i32
    %15 = llvm.select %9, %0, %3 : i1, i32
    %16 = llvm.or %14, %15 : i32
    %17 = llvm.and %16, %arg1 : i32
    %18 = llvm.zext %17 : i32 to i64
    %19 = llvm.shl %18, %4 : i64
    %20 = llvm.or %18, %19 : i64
    llvm.return %20 : i64
  }
  llvm.func @nm_guard_65(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
  llvm.func @nm_guard_66(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(16 : i32) : i32
    %1 = llvm.mlir.constant(4 : i32) : i32
    %2 = llvm.mlir.constant(2 : i32) : i32
    %3 = llvm.mlir.constant(0 : i32) : i32
    %4 = llvm.mlir.constant(32 : i64) : i64
    %5 = llvm.mlir.constant(0.011287451128106699 : f64) : f64
    %6 = llvm.mlir.constant(0.030314612970565757 : f64) : f64
    %7 = llvm.fcmp "oge" %arg0, %5 : f64
    %8 = llvm.fcmp "ole" %arg0, %6 : f64
    %9 = llvm.and %7, %8 : i1
    %10 = llvm.zext %9 : i1 to i32
    %11 = llvm.select %9, %2, %3 : i1, i32
    %12 = llvm.or %10, %11 : i32
    %13 = llvm.select %9, %1, %3 : i1, i32
    %14 = llvm.or %12, %13 : i32
    %15 = llvm.select %9, %0, %3 : i1, i32
    %16 = llvm.or %14, %15 : i32
    %17 = llvm.and %16, %arg1 : i32
    %18 = llvm.zext %17 : i32 to i64
    %19 = llvm.shl %18, %4 : i64
    %20 = llvm.or %18, %19 : i64
    llvm.return %20 : i64
  }
  llvm.func @nm_guard_67(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
  llvm.func @nm_guard_68(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(16 : i32) : i32
    %1 = llvm.mlir.constant(4 : i32) : i32
    %2 = llvm.mlir.constant(2 : i32) : i32
    %3 = llvm.mlir.constant(0 : i32) : i32
    %4 = llvm.mlir.constant(32 : i64) : i64
    %5 = llvm.mlir.constant(0.012071604615079234 : f64) : f64
    %6 = llvm.mlir.constant(0.029122752927018682 : f64) : f64
    %7 = llvm.fcmp "oge" %arg0, %5 : f64
    %8 = llvm.fcmp "ole" %arg0, %6 : f64
    %9 = llvm.and %7, %8 : i1
    %10 = llvm.zext %9 : i1 to i32
    %11 = llvm.select %9, %2, %3 : i1, i32
    %12 = llvm.or %10, %11 : i32
    %13 = llvm.select %9, %1, %3 : i1, i32
    %14 = llvm.or %12, %13 : i32
    %15 = llvm.select %9, %0, %3 : i1, i32
    %16 = llvm.or %14, %15 : i32
    %17 = llvm.and %16, %arg1 : i32
    %18 = llvm.zext %17 : i32 to i64
    %19 = llvm.shl %18, %4 : i64
    %20 = llvm.or %18, %19 : i64
    llvm.return %20 : i64
  }
  llvm.func @nm_guard_69(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
  llvm.func @nm_guard_70(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(16 : i32) : i32
    %1 = llvm.mlir.constant(4 : i32) : i32
    %2 = llvm.mlir.constant(2 : i32) : i32
    %3 = llvm.mlir.constant(0 : i32) : i32
    %4 = llvm.mlir.constant(32 : i64) : i64
    %5 = llvm.mlir.constant(0.012071604615079234 : f64) : f64
    %6 = llvm.mlir.constant(0.029122752927018682 : f64) : f64
    %7 = llvm.fcmp "oge" %arg0, %5 : f64
    %8 = llvm.fcmp "ole" %arg0, %6 : f64
    %9 = llvm.and %7, %8 : i1
    %10 = llvm.zext %9 : i1 to i32
    %11 = llvm.select %9, %2, %3 : i1, i32
    %12 = llvm.or %10, %11 : i32
    %13 = llvm.select %9, %1, %3 : i1, i32
    %14 = llvm.or %12, %13 : i32
    %15 = llvm.select %9, %0, %3 : i1, i32
    %16 = llvm.or %14, %15 : i32
    %17 = llvm.and %16, %arg1 : i32
    %18 = llvm.zext %17 : i32 to i64
    %19 = llvm.shl %18, %4 : i64
    %20 = llvm.or %18, %19 : i64
    llvm.return %20 : i64
  }
  llvm.func @nm_guard_71(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
  llvm.func @nm_guard_72(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(16 : i32) : i32
    %1 = llvm.mlir.constant(4 : i32) : i32
    %2 = llvm.mlir.constant(2 : i32) : i32
    %3 = llvm.mlir.constant(0 : i32) : i32
    %4 = llvm.mlir.constant(32 : i64) : i64
    %5 = llvm.mlir.constant(0.012127593204228022 : f64) : f64
    %6 = llvm.mlir.constant(0.028684306893725444 : f64) : f64
    %7 = llvm.fcmp "oge" %arg0, %5 : f64
    %8 = llvm.fcmp "ole" %arg0, %6 : f64
    %9 = llvm.and %7, %8 : i1
    %10 = llvm.zext %9 : i1 to i32
    %11 = llvm.select %9, %2, %3 : i1, i32
    %12 = llvm.or %10, %11 : i32
    %13 = llvm.select %9, %1, %3 : i1, i32
    %14 = llvm.or %12, %13 : i32
    %15 = llvm.select %9, %0, %3 : i1, i32
    %16 = llvm.or %14, %15 : i32
    %17 = llvm.and %16, %arg1 : i32
    %18 = llvm.zext %17 : i32 to i64
    %19 = llvm.shl %18, %4 : i64
    %20 = llvm.or %18, %19 : i64
    llvm.return %20 : i64
  }
  llvm.func @nm_guard_73(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
  llvm.func @nm_guard_74(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(16 : i32) : i32
    %1 = llvm.mlir.constant(4 : i32) : i32
    %2 = llvm.mlir.constant(2 : i32) : i32
    %3 = llvm.mlir.constant(0 : i32) : i32
    %4 = llvm.mlir.constant(32 : i64) : i64
    %5 = llvm.mlir.constant(0.012127593204228022 : f64) : f64
    %6 = llvm.mlir.constant(0.028684306893725444 : f64) : f64
    %7 = llvm.fcmp "oge" %arg0, %5 : f64
    %8 = llvm.fcmp "ole" %arg0, %6 : f64
    %9 = llvm.and %7, %8 : i1
    %10 = llvm.zext %9 : i1 to i32
    %11 = llvm.select %9, %2, %3 : i1, i32
    %12 = llvm.or %10, %11 : i32
    %13 = llvm.select %9, %1, %3 : i1, i32
    %14 = llvm.or %12, %13 : i32
    %15 = llvm.select %9, %0, %3 : i1, i32
    %16 = llvm.or %14, %15 : i32
    %17 = llvm.and %16, %arg1 : i32
    %18 = llvm.zext %17 : i32 to i64
    %19 = llvm.shl %18, %4 : i64
    %20 = llvm.or %18, %19 : i64
    llvm.return %20 : i64
  }
  llvm.func @nm_guard_75(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
  llvm.func @nm_guard_76(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(16 : i32) : i32
    %1 = llvm.mlir.constant(4 : i32) : i32
    %2 = llvm.mlir.constant(2 : i32) : i32
    %3 = llvm.mlir.constant(0 : i32) : i32
    %4 = llvm.mlir.constant(32 : i64) : i64
    %5 = llvm.mlir.constant(0.011293294610196748 : f64) : f64
    %6 = llvm.mlir.constant(0.028264202567302631 : f64) : f64
    %7 = llvm.fcmp "oge" %arg0, %5 : f64
    %8 = llvm.fcmp "ole" %arg0, %6 : f64
    %9 = llvm.and %7, %8 : i1
    %10 = llvm.zext %9 : i1 to i32
    %11 = llvm.select %9, %2, %3 : i1, i32
    %12 = llvm.or %10, %11 : i32
    %13 = llvm.select %9, %1, %3 : i1, i32
    %14 = llvm.or %12, %13 : i32
    %15 = llvm.select %9, %0, %3 : i1, i32
    %16 = llvm.or %14, %15 : i32
    %17 = llvm.and %16, %arg1 : i32
    %18 = llvm.zext %17 : i32 to i64
    %19 = llvm.shl %18, %4 : i64
    %20 = llvm.or %18, %19 : i64
    llvm.return %20 : i64
  }
  llvm.func @nm_guard_77(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
  llvm.func @nm_guard_78(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(16 : i32) : i32
    %1 = llvm.mlir.constant(4 : i32) : i32
    %2 = llvm.mlir.constant(2 : i32) : i32
    %3 = llvm.mlir.constant(0 : i32) : i32
    %4 = llvm.mlir.constant(32 : i64) : i64
    %5 = llvm.mlir.constant(0.011293294610196748 : f64) : f64
    %6 = llvm.mlir.constant(0.028264202567302631 : f64) : f64
    %7 = llvm.fcmp "oge" %arg0, %5 : f64
    %8 = llvm.fcmp "ole" %arg0, %6 : f64
    %9 = llvm.and %7, %8 : i1
    %10 = llvm.zext %9 : i1 to i32
    %11 = llvm.select %9, %2, %3 : i1, i32
    %12 = llvm.or %10, %11 : i32
    %13 = llvm.select %9, %1, %3 : i1, i32
    %14 = llvm.or %12, %13 : i32
    %15 = llvm.select %9, %0, %3 : i1, i32
    %16 = llvm.or %14, %15 : i32
    %17 = llvm.and %16, %arg1 : i32
    %18 = llvm.zext %17 : i32 to i64
    %19 = llvm.shl %18, %4 : i64
    %20 = llvm.or %18, %19 : i64
    llvm.return %20 : i64
  }
  llvm.func @nm_guard_79(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
  llvm.func @nm_guard_80(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(16 : i32) : i32
    %1 = llvm.mlir.constant(4 : i32) : i32
    %2 = llvm.mlir.constant(2 : i32) : i32
    %3 = llvm.mlir.constant(0 : i32) : i32
    %4 = llvm.mlir.constant(32 : i64) : i64
    %5 = llvm.mlir.constant(0.011445150493486747 : f64) : f64
    %6 = llvm.mlir.constant(0.028767734306374779 : f64) : f64
    %7 = llvm.fcmp "oge" %arg0, %5 : f64
    %8 = llvm.fcmp "ole" %arg0, %6 : f64
    %9 = llvm.and %7, %8 : i1
    %10 = llvm.zext %9 : i1 to i32
    %11 = llvm.select %9, %2, %3 : i1, i32
    %12 = llvm.or %10, %11 : i32
    %13 = llvm.select %9, %1, %3 : i1, i32
    %14 = llvm.or %12, %13 : i32
    %15 = llvm.select %9, %0, %3 : i1, i32
    %16 = llvm.or %14, %15 : i32
    %17 = llvm.and %16, %arg1 : i32
    %18 = llvm.zext %17 : i32 to i64
    %19 = llvm.shl %18, %4 : i64
    %20 = llvm.or %18, %19 : i64
    llvm.return %20 : i64
  }
  llvm.func @nm_guard_81(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
  llvm.func @nm_guard_82(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(16 : i32) : i32
    %1 = llvm.mlir.constant(4 : i32) : i32
    %2 = llvm.mlir.constant(2 : i32) : i32
    %3 = llvm.mlir.constant(0 : i32) : i32
    %4 = llvm.mlir.constant(32 : i64) : i64
    %5 = llvm.mlir.constant(0.011445150493486747 : f64) : f64
    %6 = llvm.mlir.constant(0.028767734306374779 : f64) : f64
    %7 = llvm.fcmp "oge" %arg0, %5 : f64
    %8 = llvm.fcmp "ole" %arg0, %6 : f64
    %9 = llvm.and %7, %8 : i1
    %10 = llvm.zext %9 : i1 to i32
    %11 = llvm.select %9, %2, %3 : i1, i32
    %12 = llvm.or %10, %11 : i32
    %13 = llvm.select %9, %1, %3 : i1, i32
    %14 = llvm.or %12, %13 : i32
    %15 = llvm.select %9, %0, %3 : i1, i32
    %16 = llvm.or %14, %15 : i32
    %17 = llvm.and %16, %arg1 : i32
    %18 = llvm.zext %17 : i32 to i64
    %19 = llvm.shl %18, %4 : i64
    %20 = llvm.or %18, %19 : i64
    llvm.return %20 : i64
  }
  llvm.func @nm_guard_83(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
  llvm.func @nm_guard_84(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(16 : i32) : i32
    %1 = llvm.mlir.constant(4 : i32) : i32
    %2 = llvm.mlir.constant(2 : i32) : i32
    %3 = llvm.mlir.constant(0 : i32) : i32
    %4 = llvm.mlir.constant(32 : i64) : i64
    %5 = llvm.mlir.constant(0.012145532665896288 : f64) : f64
    %6 = llvm.mlir.constant(0.027672867587637894 : f64) : f64
    %7 = llvm.fcmp "oge" %arg0, %5 : f64
    %8 = llvm.fcmp "ole" %arg0, %6 : f64
    %9 = llvm.and %7, %8 : i1
    %10 = llvm.zext %9 : i1 to i32
    %11 = llvm.select %9, %2, %3 : i1, i32
    %12 = llvm.or %10, %11 : i32
    %13 = llvm.select %9, %1, %3 : i1, i32
    %14 = llvm.or %12, %13 : i32
    %15 = llvm.select %9, %0, %3 : i1, i32
    %16 = llvm.or %14, %15 : i32
    %17 = llvm.and %16, %arg1 : i32
    %18 = llvm.zext %17 : i32 to i64
    %19 = llvm.shl %18, %4 : i64
    %20 = llvm.or %18, %19 : i64
    llvm.return %20 : i64
  }
  llvm.func @nm_guard_85(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
  llvm.func @nm_guard_86(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(16 : i32) : i32
    %1 = llvm.mlir.constant(4 : i32) : i32
    %2 = llvm.mlir.constant(2 : i32) : i32
    %3 = llvm.mlir.constant(0 : i32) : i32
    %4 = llvm.mlir.constant(32 : i64) : i64
    %5 = llvm.mlir.constant(0.012145532665896288 : f64) : f64
    %6 = llvm.mlir.constant(0.027672867587637894 : f64) : f64
    %7 = llvm.fcmp "oge" %arg0, %5 : f64
    %8 = llvm.fcmp "ole" %arg0, %6 : f64
    %9 = llvm.and %7, %8 : i1
    %10 = llvm.zext %9 : i1 to i32
    %11 = llvm.select %9, %2, %3 : i1, i32
    %12 = llvm.or %10, %11 : i32
    %13 = llvm.select %9, %1, %3 : i1, i32
    %14 = llvm.or %12, %13 : i32
    %15 = llvm.select %9, %0, %3 : i1, i32
    %16 = llvm.or %14, %15 : i32
    %17 = llvm.and %16, %arg1 : i32
    %18 = llvm.zext %17 : i32 to i64
    %19 = llvm.shl %18, %4 : i64
    %20 = llvm.or %18, %19 : i64
    llvm.return %20 : i64
  }
  llvm.func @nm_guard_87(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
  llvm.func @nm_guard_88(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(16 : i32) : i32
    %1 = llvm.mlir.constant(4 : i32) : i32
    %2 = llvm.mlir.constant(2 : i32) : i32
    %3 = llvm.mlir.constant(0 : i32) : i32
    %4 = llvm.mlir.constant(32 : i64) : i64
    %5 = llvm.mlir.constant(0.012371617828868054 : f64) : f64
    %6 = llvm.mlir.constant(0.02744940268940433 : f64) : f64
    %7 = llvm.fcmp "oge" %arg0, %5 : f64
    %8 = llvm.fcmp "ole" %arg0, %6 : f64
    %9 = llvm.and %7, %8 : i1
    %10 = llvm.zext %9 : i1 to i32
    %11 = llvm.select %9, %2, %3 : i1, i32
    %12 = llvm.or %10, %11 : i32
    %13 = llvm.select %9, %1, %3 : i1, i32
    %14 = llvm.or %12, %13 : i32
    %15 = llvm.select %9, %0, %3 : i1, i32
    %16 = llvm.or %14, %15 : i32
    %17 = llvm.and %16, %arg1 : i32
    %18 = llvm.zext %17 : i32 to i64
    %19 = llvm.shl %18, %4 : i64
    %20 = llvm.or %18, %19 : i64
    llvm.return %20 : i64
  }
  llvm.func @nm_guard_89(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
  llvm.func @nm_guard_90(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(16 : i32) : i32
    %1 = llvm.mlir.constant(4 : i32) : i32
    %2 = llvm.mlir.constant(2 : i32) : i32
    %3 = llvm.mlir.constant(0 : i32) : i32
    %4 = llvm.mlir.constant(32 : i64) : i64
    %5 = llvm.mlir.constant(0.012371617828868054 : f64) : f64
    %6 = llvm.mlir.constant(0.02744940268940433 : f64) : f64
    %7 = llvm.fcmp "oge" %arg0, %5 : f64
    %8 = llvm.fcmp "ole" %arg0, %6 : f64
    %9 = llvm.and %7, %8 : i1
    %10 = llvm.zext %9 : i1 to i32
    %11 = llvm.select %9, %2, %3 : i1, i32
    %12 = llvm.or %10, %11 : i32
    %13 = llvm.select %9, %1, %3 : i1, i32
    %14 = llvm.or %12, %13 : i32
    %15 = llvm.select %9, %0, %3 : i1, i32
    %16 = llvm.or %14, %15 : i32
    %17 = llvm.and %16, %arg1 : i32
    %18 = llvm.zext %17 : i32 to i64
    %19 = llvm.shl %18, %4 : i64
    %20 = llvm.or %18, %19 : i64
    llvm.return %20 : i64
  }
  llvm.func @nm_guard_91(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
  llvm.func @nm_guard_92(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(16 : i32) : i32
    %1 = llvm.mlir.constant(4 : i32) : i32
    %2 = llvm.mlir.constant(2 : i32) : i32
    %3 = llvm.mlir.constant(0 : i32) : i32
    %4 = llvm.mlir.constant(32 : i64) : i64
    %5 = llvm.mlir.constant(0.012204199808798402 : f64) : f64
    %6 = llvm.mlir.constant(0.027991655709511624 : f64) : f64
    %7 = llvm.fcmp "oge" %arg0, %5 : f64
    %8 = llvm.fcmp "ole" %arg0, %6 : f64
    %9 = llvm.and %7, %8 : i1
    %10 = llvm.zext %9 : i1 to i32
    %11 = llvm.select %9, %2, %3 : i1, i32
    %12 = llvm.or %10, %11 : i32
    %13 = llvm.select %9, %1, %3 : i1, i32
    %14 = llvm.or %12, %13 : i32
    %15 = llvm.select %9, %0, %3 : i1, i32
    %16 = llvm.or %14, %15 : i32
    %17 = llvm.and %16, %arg1 : i32
    %18 = llvm.zext %17 : i32 to i64
    %19 = llvm.shl %18, %4 : i64
    %20 = llvm.or %18, %19 : i64
    llvm.return %20 : i64
  }
  llvm.func @nm_guard_93(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
  llvm.func @nm_guard_94(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(16 : i32) : i32
    %1 = llvm.mlir.constant(4 : i32) : i32
    %2 = llvm.mlir.constant(2 : i32) : i32
    %3 = llvm.mlir.constant(0 : i32) : i32
    %4 = llvm.mlir.constant(32 : i64) : i64
    %5 = llvm.mlir.constant(0.012204199808798402 : f64) : f64
    %6 = llvm.mlir.constant(0.027991655709511624 : f64) : f64
    %7 = llvm.fcmp "oge" %arg0, %5 : f64
    %8 = llvm.fcmp "ole" %arg0, %6 : f64
    %9 = llvm.and %7, %8 : i1
    %10 = llvm.zext %9 : i1 to i32
    %11 = llvm.select %9, %2, %3 : i1, i32
    %12 = llvm.or %10, %11 : i32
    %13 = llvm.select %9, %1, %3 : i1, i32
    %14 = llvm.or %12, %13 : i32
    %15 = llvm.select %9, %0, %3 : i1, i32
    %16 = llvm.or %14, %15 : i32
    %17 = llvm.and %16, %arg1 : i32
    %18 = llvm.zext %17 : i32 to i64
    %19 = llvm.shl %18, %4 : i64
    %20 = llvm.or %18, %19 : i64
    llvm.return %20 : i64
  }
  llvm.func @nm_guard_95(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
  llvm.func @nm_guard_96(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(16 : i32) : i32
    %1 = llvm.mlir.constant(4 : i32) : i32
    %2 = llvm.mlir.constant(0.018457889607377112 : f64) : f64
    %3 = llvm.mlir.constant(0.072345349444870949 : f64) : f64
    %4 = llvm.mlir.constant(0.40235194332473662 : f64) : f64
    %5 = llvm.mlir.constant(2 : i32) : i32
    %6 = llvm.mlir.constant(0 : i32) : i32
    %7 = llvm.mlir.constant(0.000000e+00 : f64) : f64
    %8 = llvm.mlir.constant(1.7976931348623157E+308 : f64) : f64
    %9 = llvm.mlir.constant(-1.7976931348623157E+308 : f64) : f64
    %10 = llvm.mlir.constant(1.000000e-01 : f64) : f64
    %11 = llvm.mlir.constant(32 : i64) : i64
    %12 = llvm.mlir.constant(0.010673864707346327 : f64) : f64
    %13 = llvm.mlir.constant(0.027698546828932684 : f64) : f64
    %14 = llvm.fcmp "oge" %arg0, %12 : f64
    %15 = llvm.fcmp "ole" %arg0, %13 : f64
    %16 = llvm.and %14, %15 : i1
    %17 = llvm.zext %16 : i1 to i32
    %18 = llvm.select %16, %5, %6 : i1, i32
    %19 = llvm.or %17, %18 : i32
    %20 = llvm.select %16, %1, %6 : i1, i32
    %21 = llvm.fmul %arg0, %4 : f64
    %22 = llvm.fadd %21, %3 : f64
    %23 = llvm.fcmp "oge" %22, %9 : f64
    %24 = llvm.fcmp "ole" %22, %8 : f64
    %25 = llvm.and %23, %24 : i1
    %26 = llvm.fcmp "ogt" %22, %7 : f64
    %27 = llvm.select %26, %22, %7 : i1, f64
    %28 = llvm.fadd %27, %2 : f64
    %29 = llvm.fcmp "ole" %28, %10 : f64
    %30 = llvm.and %25, %29 : i1
    %31 = llvm.and %16, %30 : i1
    %32 = llvm.select %31, %1, %6 : i1, i32
    %33 = llvm.or %19, %20 : i32
    %34 = llvm.or %19, %32 : i32
    %35 = llvm.select %16, %0, %6 : i1, i32
    %36 = llvm.or %33, %35 : i32
    %37 = llvm.or %34, %35 : i32
    %38 = llvm.and %36, %arg1 : i32
    %39 = llvm.and %37, %arg1 : i32
    %40 = llvm.zext %38 : i32 to i64
    %41 = llvm.zext %39 : i32 to i64
    %42 = llvm.shl %41, %11 : i64
    %43 = llvm.or %40, %42 : i64
    llvm.return %43 : i64
  }
  llvm.func @nm_guard_97(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
  llvm.func @nm_guard_98(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(16 : i32) : i32
    %1 = llvm.mlir.constant(4 : i32) : i32
    %2 = llvm.mlir.constant(2 : i32) : i32
    %3 = llvm.mlir.constant(0 : i32) : i32
    %4 = llvm.mlir.constant(32 : i64) : i64
    %5 = llvm.mlir.constant(0.010673864707346327 : f64) : f64
    %6 = llvm.mlir.constant(0.027698546828932684 : f64) : f64
    %7 = llvm.fcmp "oge" %arg0, %5 : f64
    %8 = llvm.fcmp "ole" %arg0, %6 : f64
    %9 = llvm.and %7, %8 : i1
    %10 = llvm.zext %9 : i1 to i32
    %11 = llvm.select %9, %2, %3 : i1, i32
    %12 = llvm.or %10, %11 : i32
    %13 = llvm.select %9, %1, %3 : i1, i32
    %14 = llvm.or %12, %13 : i32
    %15 = llvm.select %9, %0, %3 : i1, i32
    %16 = llvm.or %14, %15 : i32
    %17 = llvm.and %16, %arg1 : i32
    %18 = llvm.zext %17 : i32 to i64
    %19 = llvm.shl %18, %4 : i64
    %20 = llvm.or %18, %19 : i64
    llvm.return %20 : i64
  }
  llvm.func @nm_guard_99(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
  llvm.func @nm_guard_100(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(16 : i32) : i32
    %1 = llvm.mlir.constant(4 : i32) : i32
    %2 = llvm.mlir.constant(2 : i32) : i32
    %3 = llvm.mlir.constant(0 : i32) : i32
    %4 = llvm.mlir.constant(32 : i64) : i64
    %5 = llvm.mlir.constant(0.011527900892144408 : f64) : f64
    %6 = llvm.mlir.constant(0.02981038356829397 : f64) : f64
    %7 = llvm.fcmp "oge" %arg0, %5 : f64
    %8 = llvm.fcmp "ole" %arg0, %6 : f64
    %9 = llvm.and %7, %8 : i1
    %10 = llvm.zext %9 : i1 to i32
    %11 = llvm.select %9, %2, %3 : i1, i32
    %12 = llvm.or %10, %11 : i32
    %13 = llvm.select %9, %1, %3 : i1, i32
    %14 = llvm.or %12, %13 : i32
    %15 = llvm.select %9, %0, %3 : i1, i32
    %16 = llvm.or %14, %15 : i32
    %17 = llvm.and %16, %arg1 : i32
    %18 = llvm.zext %17 : i32 to i64
    %19 = llvm.shl %18, %4 : i64
    %20 = llvm.or %18, %19 : i64
    llvm.return %20 : i64
  }
  llvm.func @nm_guard_101(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
  llvm.func @nm_guard_102(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(16 : i32) : i32
    %1 = llvm.mlir.constant(4 : i32) : i32
    %2 = llvm.mlir.constant(2 : i32) : i32
    %3 = llvm.mlir.constant(0 : i32) : i32
    %4 = llvm.mlir.constant(32 : i64) : i64
    %5 = llvm.mlir.constant(0.011527900892144408 : f64) : f64
    %6 = llvm.mlir.constant(0.02981038356829397 : f64) : f64
    %7 = llvm.fcmp "oge" %arg0, %5 : f64
    %8 = llvm.fcmp "ole" %arg0, %6 : f64
    %9 = llvm.and %7, %8 : i1
    %10 = llvm.zext %9 : i1 to i32
    %11 = llvm.select %9, %2, %3 : i1, i32
    %12 = llvm.or %10, %11 : i32
    %13 = llvm.select %9, %1, %3 : i1, i32
    %14 = llvm.or %12, %13 : i32
    %15 = llvm.select %9, %0, %3 : i1, i32
    %16 = llvm.or %14, %15 : i32
    %17 = llvm.and %16, %arg1 : i32
    %18 = llvm.zext %17 : i32 to i64
    %19 = llvm.shl %18, %4 : i64
    %20 = llvm.or %18, %19 : i64
    llvm.return %20 : i64
  }
  llvm.func @nm_guard_103(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
  llvm.func @nm_guard_104(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(16 : i32) : i32
    %1 = llvm.mlir.constant(4 : i32) : i32
    %2 = llvm.mlir.constant(0.024021696446427016 : f64) : f64
    %3 = llvm.mlir.constant(0.060874668843239388 : f64) : f64
    %4 = llvm.mlir.constant(0.92818356467452656 : f64) : f64
    %5 = llvm.mlir.constant(2 : i32) : i32
    %6 = llvm.mlir.constant(0 : i32) : i32
    %7 = llvm.mlir.constant(0.000000e+00 : f64) : f64
    %8 = llvm.mlir.constant(1.7976931348623157E+308 : f64) : f64
    %9 = llvm.mlir.constant(-1.7976931348623157E+308 : f64) : f64
    %10 = llvm.mlir.constant(1.000000e-01 : f64) : f64
    %11 = llvm.mlir.constant(32 : i64) : i64
    %12 = llvm.mlir.constant(0.012485478355918841 : f64) : f64
    %13 = llvm.mlir.constant(0.029218158863185604 : f64) : f64
    %14 = llvm.fcmp "oge" %arg0, %12 : f64
    %15 = llvm.fcmp "ole" %arg0, %13 : f64
    %16 = llvm.and %14, %15 : i1
    %17 = llvm.zext %16 : i1 to i32
    %18 = llvm.select %16, %5, %6 : i1, i32
    %19 = llvm.or %17, %18 : i32
    %20 = llvm.select %16, %1, %6 : i1, i32
    %21 = llvm.fmul %arg0, %4 : f64
    %22 = llvm.fadd %21, %3 : f64
    %23 = llvm.fcmp "oge" %22, %9 : f64
    %24 = llvm.fcmp "ole" %22, %8 : f64
    %25 = llvm.and %23, %24 : i1
    %26 = llvm.fcmp "ogt" %22, %7 : f64
    %27 = llvm.select %26, %22, %7 : i1, f64
    %28 = llvm.fadd %27, %2 : f64
    %29 = llvm.fcmp "ole" %28, %10 : f64
    %30 = llvm.and %25, %29 : i1
    %31 = llvm.and %16, %30 : i1
    %32 = llvm.select %31, %1, %6 : i1, i32
    %33 = llvm.or %19, %20 : i32
    %34 = llvm.or %19, %32 : i32
    %35 = llvm.select %16, %0, %6 : i1, i32
    %36 = llvm.or %33, %35 : i32
    %37 = llvm.or %34, %35 : i32
    %38 = llvm.and %36, %arg1 : i32
    %39 = llvm.and %37, %arg1 : i32
    %40 = llvm.zext %38 : i32 to i64
    %41 = llvm.zext %39 : i32 to i64
    %42 = llvm.shl %41, %11 : i64
    %43 = llvm.or %40, %42 : i64
    llvm.return %43 : i64
  }
  llvm.func @nm_guard_105(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
  llvm.func @nm_guard_106(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(16 : i32) : i32
    %1 = llvm.mlir.constant(4 : i32) : i32
    %2 = llvm.mlir.constant(2 : i32) : i32
    %3 = llvm.mlir.constant(0 : i32) : i32
    %4 = llvm.mlir.constant(32 : i64) : i64
    %5 = llvm.mlir.constant(0.012485478355918841 : f64) : f64
    %6 = llvm.mlir.constant(0.029218158863185604 : f64) : f64
    %7 = llvm.fcmp "oge" %arg0, %5 : f64
    %8 = llvm.fcmp "ole" %arg0, %6 : f64
    %9 = llvm.and %7, %8 : i1
    %10 = llvm.zext %9 : i1 to i32
    %11 = llvm.select %9, %2, %3 : i1, i32
    %12 = llvm.or %10, %11 : i32
    %13 = llvm.select %9, %1, %3 : i1, i32
    %14 = llvm.or %12, %13 : i32
    %15 = llvm.select %9, %0, %3 : i1, i32
    %16 = llvm.or %14, %15 : i32
    %17 = llvm.and %16, %arg1 : i32
    %18 = llvm.zext %17 : i32 to i64
    %19 = llvm.shl %18, %4 : i64
    %20 = llvm.or %18, %19 : i64
    llvm.return %20 : i64
  }
  llvm.func @nm_guard_107(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
  llvm.func @nm_guard_108(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(16 : i32) : i32
    %1 = llvm.mlir.constant(2 : i32) : i32
    %2 = llvm.mlir.constant(0 : i32) : i32
    %3 = llvm.mlir.constant(32 : i64) : i64
    %4 = llvm.mlir.constant(0.012576042647615375 : f64) : f64
    %5 = llvm.mlir.constant(0.031999490566642329 : f64) : f64
    %6 = llvm.fcmp "oge" %arg0, %4 : f64
    %7 = llvm.fcmp "ole" %arg0, %5 : f64
    %8 = llvm.and %6, %7 : i1
    %9 = llvm.zext %8 : i1 to i32
    %10 = llvm.select %8, %1, %2 : i1, i32
    %11 = llvm.or %9, %10 : i32
    %12 = llvm.select %8, %0, %2 : i1, i32
    %13 = llvm.or %11, %12 : i32
    %14 = llvm.and %13, %arg1 : i32
    %15 = llvm.zext %14 : i32 to i64
    %16 = llvm.shl %15, %3 : i64
    %17 = llvm.or %15, %16 : i64
    llvm.return %17 : i64
  }
  llvm.func @nm_guard_109(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
  llvm.func @nm_guard_110(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(16 : i32) : i32
    %1 = llvm.mlir.constant(4 : i32) : i32
    %2 = llvm.mlir.constant(2 : i32) : i32
    %3 = llvm.mlir.constant(0 : i32) : i32
    %4 = llvm.mlir.constant(32 : i64) : i64
    %5 = llvm.mlir.constant(0.012576042647615375 : f64) : f64
    %6 = llvm.mlir.constant(0.031999490566642329 : f64) : f64
    %7 = llvm.fcmp "oge" %arg0, %5 : f64
    %8 = llvm.fcmp "ole" %arg0, %6 : f64
    %9 = llvm.and %7, %8 : i1
    %10 = llvm.zext %9 : i1 to i32
    %11 = llvm.select %9, %2, %3 : i1, i32
    %12 = llvm.or %10, %11 : i32
    %13 = llvm.select %9, %1, %3 : i1, i32
    %14 = llvm.or %12, %13 : i32
    %15 = llvm.select %9, %0, %3 : i1, i32
    %16 = llvm.or %14, %15 : i32
    %17 = llvm.and %16, %arg1 : i32
    %18 = llvm.zext %17 : i32 to i64
    %19 = llvm.shl %18, %4 : i64
    %20 = llvm.or %18, %19 : i64
    llvm.return %20 : i64
  }
  llvm.func @nm_guard_111(%arg0: f64, %arg1: i32) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
}

