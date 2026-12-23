#!/usr/bin/env python3
"""Ahead-of-time partial evaluation of a frozen multi-precision native policy.

Emits a C++17 specialization for each calibrated layer/projection/hardware region.
Compile the generated header with the native selector. No live runtime state is
folded: feature range, error, availability, cost, transition and fallback stay dynamic.
"""
import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
import struct
from pathlib import Path

GGML = ("wfp32-afp32", "wfp32-abf16", "wfp32-a8", "wfp32-a4",
        "w8-afp32", "w8-abf16", "w8-a8", "w8-a4",
        "w4-afp32", "w4-abf16", "w4-a8", "w4-a4",
        "w3-afp32", "w3-abf16", "w3-a8", "w3-a4",
        "w6-afp32", "w6-abf16", "w6-a8", "w2-a8", "w4-a6")
ANYPREC = GGML[:4] + tuple(f"w{bits}-{a}" for bits in range(3, 9)
                          for a in ("afp32", "abf16", "a8", "a4")) + ("w4-a6",)
NATIVE_ONLY = tuple(n for n in GGML if n == "wfp32-afp32" or n in ("w8-a8", "w6-a8", "w4-a8", "w3-a8", "w2-a8"))
FIELDS = ("low", "high", "weight_slope", "weight_intercept", "activation_slope",
          "activation_intercept", "joint_slope", "joint_intercept", "margin",
          "cost_us", "inspection_us", "prepare_us", "fallback_inspection_us")

@dataclass(frozen=True)
class Row:
    samples: int
    values: tuple
    def endpoint(self, x):
        slope, intercept, margin = self.values[6:9]
        pred = slope * x + intercept
        return max(0.0, pred) + margin if math.isfinite(pred) else pred
    def classification(self, budget):
        low, high = map(self.endpoint, self.values[:2])
        if not (math.isfinite(low) and math.isfinite(high)):
            return "conditional"
        if min(low, high) > budget:
            return "impossible"
        if max(low, high) <= budget:
            return "within_fitted_budget"
        return "conditional"
    def cpp(self):
        return "Policy{" + ", ".join([str(self.samples)] + [v.hex() for v in self.values]) + "}"

def read_policy(path, names=None):
    lines = path.read_text().splitlines()
    schema, key, k, feature, budget = lines[0].split()
    k, budget = int(k), float(budget)
    if schema not in ("nm-multi-v3", "nm-multi-v3-anyprec", "nm-multi-v3-ggml-dot"):
        raise ValueError("Unknown native policy schema " + schema)
    if not (1 <= k <= 1024 and math.isfinite(budget) and 0 <= budget <= 1 and
            feature in ("peak_rms", "a8_residual") and key.isalnum()):
        raise ValueError("Invalid policy identity, feature, risk parameter or budget")
    names = tuple(names) if names else (ANYPREC if schema == "nm-multi-v3-anyprec" else NATIVE_ONLY if schema == "nm-multi-v3-ggml-dot" else GGML)
    if not (1 <= len(names) <= 29 and len(set(names)) == len(names) and names[0] == "wfp32-afp32"):
        raise ValueError("Invalid precision registry")
    regions = {}
    for line in lines[1:]:
        l,p,name,h,s,*values = line.split()
        l,p,h,s = map(int,(l,p,h,s))
        v = tuple(map(float, values))
        if (len(v)!=len(FIELDS) or not all(map(math.isfinite,v)) or not 0 <= l < 64 or
                p not in (0,1) or h not in (0,1) or s < 16 or name not in names or
                v[0]<0 or v[0]>v[1] or v[8]<0 or v[9]<=0 or min(v[10:])<0 or v[12]>v[10]):
            raise ValueError("Invalid policy row: "+line)
        rid = l*4+p*2+h
        cells = regions.setdefault(rid,{})
        if name in cells:
            raise ValueError("Duplicate policy row: "+line)
        cells[name] = Row(s,v)
    if not regions:
        raise ValueError("No calibrated regions")
    # Uncalibrated hardware states remain empty and use the existing fallback.
    for layer in {r//4 for r in regions}:
        for offset in range(4):
            regions.setdefault(layer*4+offset,{})
    return schema,key,k,feature,budget,names,regions

def mlir_float(v):
    # Exact IEEE-754 hexadecimal bit pattern, not a rounded decimal literal.
    return f"0x{struct.unpack('>Q',struct.pack('>d',v))[0]:016X}"

def emit_mlir(regions, names, budget, path):
    """Emit target-independent guards and preserve all dynamic boundary checks.

    Each C-ABI function returns range bits in low 32, error-valid bits in high
    32. Only statically possible cells occur in the IR. Ordered comparisons
    and explicit finiteness preserve the interpreter's empirical safety guard.
    """
    out=["// Generated policy guard IR; no fast-math.", "module {"]
    for rid,cells in sorted(regions.items()):
        candidates=[(i,cells[n]) for i,n in enumerate(names) if n in cells and cells[n].classification(budget)!="impossible"]
        out += [f"  func.func @nm_guard_{rid}(%feature: f64, %viable: i32) -> i64 {{",
                "    %zero32 = arith.constant 0 : i32", "    %zero = arith.constant 0.0 : f64",
                f"    %max = arith.constant {mlir_float(float.fromhex('0x1.fffffffffffffp+1023'))} : f64",
                f"    %min = arith.constant {mlir_float(-float.fromhex('0x1.fffffffffffffp+1023'))} : f64",
                f"    %budget = arith.constant {mlir_float(budget)} : f64",
                "    %shift = arith.constant 32 : i64"]
        acc_r=acc_q="%zero32"
        for i,row in candidates:
            tag=f"_{i}"; a=lambda name: "%"+name+tag
            low,high,*_=row.values;slope,intercept,margin=row.values[6:9]
            for name,value in (("lo",low),("hi",high),("slope",slope),("intercept",intercept),("margin",margin)):
                out.append(f"    {a(name)} = arith.constant {mlir_float(value)} : f64")
            out += [f"    {a('bit')} = arith.constant {1<<i} : i32",
                    f"    {a('lo_ok')} = arith.cmpf oge, %feature, {a('lo')} : f64",
                    f"    {a('hi_ok')} = arith.cmpf ole, %feature, {a('hi')} : f64",
                    f"    {a('range')} = arith.andi {a('lo_ok')}, {a('hi_ok')} : i1",
                    f"    {a('rangebit')} = arith.select {a('range')}, {a('bit')}, %zero32 : i32"]
            if row.classification(budget) == "within_fitted_budget":
                # The clamped affine predictor is monotone inside the fitted
                # interval. Both endpoints pass, so the generated guard only
                # checks that interval. Native scoring still evaluates the
                # prediction and guards exact numerical boundaries.
                out.append(f"    {a('safebit')} = arith.select {a('range')}, {a('bit')}, %zero32 : i32")
            else:
                out += [f"    {a('mul')} = arith.mulf {a('slope')}, %feature : f64",
                        f"    {a('prediction')} = arith.addf {a('mul')}, {a('intercept')} : f64",
                        f"    {a('finite_lo')} = arith.cmpf oge, {a('prediction')}, %min : f64",
                        f"    {a('finite_hi')} = arith.cmpf ole, {a('prediction')}, %max : f64",
                        f"    {a('finite')} = arith.andi {a('finite_lo')}, {a('finite_hi')} : i1",
                        f"    {a('positive')} = arith.cmpf ogt, {a('prediction')}, %zero : f64",
                        f"    {a('clamp')} = arith.select {a('positive')}, {a('prediction')}, %zero : f64",
                        f"    {a('upper')} = arith.addf {a('clamp')}, {a('margin')} : f64",
                        f"    {a('under')} = arith.cmpf ole, {a('upper')}, %budget : f64",
                        f"    {a('safe0')} = arith.andi {a('finite')}, {a('under')} : i1",
                        f"    {a('safe')} = arith.andi {a('range')}, {a('safe0')} : i1",
                        f"    {a('safebit')} = arith.select {a('safe')}, {a('bit')}, %zero32 : i32"]
            out += [f"    {a('rm')} = arith.ori {acc_r}, {a('rangebit')} : i32",
                    f"    {a('qm')} = arith.ori {acc_q}, {a('safebit')} : i32"]
            acc_r,acc_q=a("rm"),a("qm")
        out += [f"    %range = arith.andi {acc_r}, %viable : i32",
                f"    %safe = arith.andi {acc_q}, %viable : i32",
                "    %rl = arith.extui %range : i32 to i64",
                "    %qh = arith.extui %safe : i32 to i64",
                "    %high = arith.shli %qh, %shift : i64",
                "    %result = arith.ori %rl, %high : i64",
                "    return %result : i64", "  }"]
    out.append("}")
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text("\n".join(out)+"\n")

def compile_policy(path, output, manifest, names=None, mlir_output=None):
    schema,key,k,feature,budget,names,regions=read_policy(path,names)
    counts=Counter()
    out=["// Generated by tools/compile_policy.py; do not edit.",
         "#pragma once", '#include "policy_selector.hpp"', "#include <string_view>",
         "namespace nm_llm::multi::generated {", "using namespace policy;",
         f'inline constexpr std::string_view schema = "{schema}", key = "{key}", feature = "{feature}";',
         f"inline constexpr int k = {k};",f"inline constexpr double budget = {budget.hex()};",
         f"inline constexpr std::array<std::string_view,{len(names)}> names{{{{" +
         ", ".join(json.dumps(n) for n in names)+"}};",
         "using Region = std::array<Policy,max_precisions>;",
         "inline bool equal(const Policy &a, const Policy &b) {",
         "  return a.samples == b.samples" + "".join(f" && a.{f} == b.{f}" for f in FIELDS)+";", "}"]
    summary=[]
    for rid,cells in sorted(regions.items()):
        rows=[cells.get(n) for n in names]
        present=[(i,r) for i,r in enumerate(rows) if r is not None]
        classes={i:r.classification(budget) for i,r in present}
        counts.update(classes.values())
        viable=[i for i,r in present if classes[i]!="impossible"]
        out.append(f"inline constexpr Region rows_{rid}{{{{"+", ".join(r.cpp() if r else "Policy{}" for r in rows)+"}};")
        out.extend(["#ifdef NM_COMPILED_MLIR_GUARD",
                    f'extern "C" std::uint64_t nm_guard_{rid}(double, std::uint32_t);',"#endif"])
        out.append(f"inline Decision select_{rid}(const Eligibility &c, double feature, double inspection, int previous, double transition) {{")
        out.extend(["  Decision best = c.status;", "  double score = -1;", "  Mask scan = c.viable;",
                    "#ifdef NM_COMPILED_MLIR_GUARD",
                    f"  const auto masks = nm_guard_{rid}(feature,c.viable);",
                    "  const auto in_range = static_cast<Mask>(masks);",
                    "  const auto safe = static_cast<Mask>(masks >> 32);",
                    "  best.out_of_range |= c.viable & ~in_range;",
                    "  best.error_budget |= in_range & ~safe;",
                    "  scan = safe;", "#endif", "  (void)scan;"])
        for i in viable:
            out.append(f"  if (scan & (Mask{{1}} << {i})) consider(rows_{rid}[{i}], {i}, feature, budget, k, inspection, previous, transition, best, score);")
        out.extend(["  (void)score; (void)feature; (void)inspection; (void)previous; (void)transition;",
                    "  return best;", "}"])
        out.append(f"inline constexpr Mask retained_{rid} = {sum(1<<i for i in viable)}U;")
        summary.append(dict(layer=rid//4,projection=(rid%4)//2,hardware=rid%2,
                            calibrated=len(present), retained=len(viable), impossible=len(present)-len(viable),
                            candidates=[names[i] for i in viable]))
    out.append("inline Mask retained(int id) { switch(id) {")
    out.extend(f"  case {r}: return retained_{r};" for r in sorted(regions))
    out.extend(["  default: return 0;", "}}"])
    out.append("inline const Region *region(int id) { switch(id) {")
    out.extend(f"  case {r}: return &rows_{r};" for r in sorted(regions))
    out.extend(["  default: return nullptr;", "}}",
                "inline bool matches(int layer, int projection, int hardware, const Policies &p) {",
                "  const auto *r = region(layer*4+projection*2+hardware);",
                "  if (!r) return false;",
                "  for (int i=0;i<max_precisions;++i) if (!equal((*r)[i],p[i][hardware])) return false;",
                "  return true;", "}",
                "using Selector = Decision (*)(const Eligibility &, double, double, int, double);",
                "inline Selector bind(int layer, int projection, int hardware) {",
                "  switch(layer*4+projection*2+hardware) {"])
    out.extend(f"  case {r}: return &select_{r};" for r in sorted(regions))
    out.extend(["  default: return nullptr;", "  }", "}",
                "inline Decision select(int layer, int projection, int hardware, const Eligibility &c, double feature, double inspection, int previous, double transition) {",
                "  const auto fn = bind(layer, projection, hardware);",
                "  return fn ? fn(c,feature,inspection,previous,transition) : fallback(c, hardware);", "}",
                "} // namespace nm_llm::multi::generated"])
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text("\n".join(out)+"\n")
    if mlir_output is not None:
        emit_mlir(regions,names,budget,mlir_output)
    live = {n for r in summary for n in r["candidates"]}
    def weight(n):
        if n.startswith("wfp32-"):
            return "wfp32"
        return "parent" if schema == "nm-multi-v3-anyprec" else n.split("-",1)[0]
    # W4 remains resident in the stock deployment even if no W4 path can
    # be selected. FP32 is mandatory for all unprofiled/failure conditions.
    retained = {"wfp32","w4"} | {weight(n) for n in live}
    configured = {"wfp32","w4"} | {weight(n) for n in names}
    manifest.write_text(json.dumps(dict(schema=schema,key=key,feature=feature,k=k,budget=budget,
        native_policy_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), registry=list(names),
        classifications=dict(counts), regions=summary, mlir_guard_module=mlir_output is not None, memory_plan={
            "scope":"global weight-family liveness across calibrated regions and hardware states",
            "retained_weight_families":sorted(retained), "prunable_weight_families":sorted(configured-retained),
            "mandatory_fallback":"wfp32", "deployment_weight":"w4",
            "runtime_pruning_supported":schema == "nm-multi-v3-ggml-dot",
            "note":"These are weight-family candidates, not measured process RSS. A retained AnyPrecision parent stores shared planes."}),indent=2)+"\n")
    return counts

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--mlir-output",type=Path,help="Emit target-independent specialized guard IR")
    parser.add_argument("--registry",help="Explicit comma-separated native registry, in native order")
    args=parser.parse_args()
    print(dict(compile_policy(args.policy,args.output,args.manifest,args.registry.split(",") if args.registry else None,args.mlir_output)))
