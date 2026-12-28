#!/usr/bin/env python3
"""Offline QEP weight correction on paired reference/stock decoder inputs.

Adapt Eq. (6)/(10) of Arai and Ichikawa, arXiv:2504.09629, to native
GGML gate/up variants. The quick mode uses a frozen stock trajectory;
the optional sequential mode refreshes the corrected upstream Q4 model
after each FFN block. No runtime correction or extra arithmetic is introduced.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import urllib.request
import zipfile

from experiment_cpu import initial_allocation, inventory, cpu_list
from llm_assets import (BINARY, DEPS, MODELS, ROOT, WEIGHT_VARIANTS, atomic_json, locked, model_python,
                       prepare, prepare_variants, sha_file, source_tree)
from llm_experiment import native, request
from multi_precision import token_fingerprint
from qep_assets import QEP_ABI, load_qep_package

QEP_PAPER = "https://arxiv.org/abs/2504.09629"
TRAIN_URL = "https://huggingface.co/datasets/ggml-org/ci/resolve/927b3642933080f1b0e811e2f916e14c292992f9/wikitext-2-raw-v1.zip"
MAGIC = b"NMQEP01\0"


def read_capture(path, samples, width, depth):
    import numpy as np
    record = np.dtype([("sample","<u4"),("layer","<u4"),("x","<f4",(width,))])
    with Path(path).open("rb") as f:
        if f.read(8) != MAGIC or f.read(8) != struct.pack("<II",width,depth):
            raise ValueError("Invalid QEP activation header")
    if Path(path).stat().st_size != 16+samples*depth*record.itemsize:
        raise ValueError("Incomplete QEP activation capture")
    records=np.memmap(path,mode="r",dtype=record,offset=16,shape=(samples*depth,))
    if not np.array_equal(records["sample"],np.repeat(np.arange(samples),depth)):
        raise ValueError("QEP sample positions differ")
    layer_order=records["layer"].reshape(samples,depth)
    if not np.all(np.sort(layer_order,axis=1)==np.arange(depth)):
        raise ValueError("Missing or duplicate QEP activation layer")
    # The callback normally emits layers in order; explicitly index the
    # recorded label rather than silently assuming scheduler traversal order.
    indices=np.argsort(layer_order,axis=1)+np.arange(samples)[:,None]*depth
    return records,indices


def paired_layer(capture, layer):
    records,indices=capture
    x=records["x"][indices[:,layer]].astype("float64")
    if not __import__("numpy").isfinite(x).all():
        raise ValueError("Nonfinite QEP activation")
    return x


def correction_map(reference, quantized, damping):
    """Compute C so row-major W* = W + alpha W C; sample-major X inputs.

    Ridge damping resolves rank deficiency. Use the smaller dual system
    when samples < width to avoid unnecessary d-by-d inversion.
    """
    import numpy as np
    x=np.asarray(reference,dtype=np.float64)
    z=np.asarray(quantized,dtype=np.float64)
    if x.shape!=z.shape or x.ndim!=2 or not np.isfinite(x).all() or not np.isfinite(z).all():
        raise ValueError("Mismatched/nonfinite QEP activations")
    n,d=z.shape
    if n<2 or d<1 or not math.isfinite(damping) or damping<=0:
        raise ValueError("Invalid QEP sample count or damping")
    delta=x-z
    ridge=max(1e-12, damping*float(np.sum(z*z))/d)
    # x,z are samples x d. Equation: delta.T @ z @ (z.T @ z + ridge I)^-1.
    if n<d:
        h=z@z.T
        h.flat[::n+1]+=ridge
        result=delta.T@np.linalg.solve(h,z)
    else:
        h=z.T@z
        h.flat[::d+1]+=ridge
        result=np.linalg.solve(h,z.T@delta).T
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite QEP correction")
    return result.astype(np.float32),ridge


def relative_error(actual,target):
    import numpy as np
    return float(np.linalg.norm(actual-target)/max(float(np.linalg.norm(target)),1e-12))


def corrected_weights(w, transform, alpha):
    import numpy as np
    if not math.isfinite(alpha) or not 0<=alpha<=1:
        raise ValueError("QEP alpha must be between zero and one")
    w=np.asarray(w,dtype=np.float32)
    corrected=w.copy() if alpha==0 else w+np.float32(alpha)*(w@transform)
    if not np.isfinite(corrected).all():
        raise ValueError("Nonfinite corrected weights")
    return corrected


def tensors(reader):
    return {t.name:t for t in reader.tensors}


def transfer_weights(source_path, destination_path, names):
    """Change exact raw tensor payloads only; preserve all GGUF metadata."""
    from gguf import GGUFReader
    import numpy as np
    src,dst=GGUFReader(source_path),GGUFReader(destination_path,"r+")
    a,b=tensors(src),tensors(dst)
    for name in names:
        source,target=a[name],b[name]
        if (source.tensor_type!=target.tensor_type or tuple(source.shape)!=tuple(target.shape) or
                source.n_bytes!=target.n_bytes or source.data.shape!=target.data.shape):
            raise ValueError(f"QEP tensor type/layout mismatch: {name}")
        np.copyto(target.data,source.data)
    dst.data.flush()


def correct_layer(reader, inputs, cfg, layer):
    import numpy as np
    from gguf import GGMLQuantizationType
    matrices=tensors(reader)
    width,rows=cfg["width"],cfg["rows"]
    x,z=(paired_layer(inputs["fit",arm],layer) for arm in ("reference","stock"))
    vx,vz=(paired_layer(inputs["check",arm],layer) for arm in ("reference","stock"))
    c,ridge=correction_map(x,z,cfg["damping"])
    x,z,vx,vz=(a.astype(np.float32) for a in (x,z,vx,vz))
    diagnostic=[]
    for p in ("up","gate"):
        name=f"blk.{layer}.ffn_{p}.weight"
        t=matrices[name]
        if t.tensor_type!=GGMLQuantizationType.F32 or t.data.shape!=(rows,width):
            raise ValueError(f"Unexpected original weight tensor: {name}")
        w=np.array(t.data,copy=True)
        wstar=corrected_weights(w,c,cfg["alpha"])
        fit_target=x@w.T
        check_target=vx@w.T
        diagnostic.append(dict(layer=layer,projection=p,alpha=cfg["alpha"],ridge=ridge,
            upstream_fit_error=relative_error(z,x),upstream_check_error=relative_error(vz,vx),
            fit_before=relative_error(z@w.T,fit_target),fit_after=relative_error(z@wstar.T,fit_target),
            check_before=relative_error(vz@w.T,check_target),check_after=relative_error(vz@wstar.T,check_target),
            weight_change=relative_error(wstar,w)))
        np.copyto(t.data,wstar)
    return diagnostic


def load_captures(cfg):
    inputs={}
    for phase,count in (("fit",cfg["fit_samples"]),("check",cfg["check_samples"])):
        for arm in ("reference","stock"):
            inputs[phase,arm]=read_capture(cfg["captures"][f"{phase}-{arm}"],count,cfg["width"],cfg["depth"])
    return inputs


def quantize_variants(cfg, source, output, layers, key):
    subprocess.run([cfg["binary"],"--pack-variants",str(source),"--include-w4","1",
                    "--variant-dir",str(output),"--variant-id",key,
                    "--layers",",".join(map(str,layers)),"--width",str(cfg["width"]),"--ffn-width",str(cfg["rows"])],
                   check=True)


def sequential_step(args):
    """Correct one not-yet-corrected upstream block and refresh its stock Q4 tensors."""
    from gguf import GGUFReader
    cfg=json.loads(Path(args.config).read_text())
    layer=cfg["layer"]
    reader=GGUFReader(cfg["working_fp32"],"r+")
    diagnostic=correct_layer(reader,load_captures(cfg),cfg,layer)
    reader.data.flush()
    del reader
    with tempfile.TemporaryDirectory(dir=Path(args.package)) as td:
        stage=Path(td)
        quantize_variants(cfg,cfg["working_fp32"],stage,[layer],"qep-sequential-step")
        names=[f"blk.{layer}.ffn_{p}.weight" for p in ("up","gate")]
        if cfg["alpha"]!=0:
            transfer_weights(stage/"w4.gguf",cfg["working_stock"],names)
    atomic_json(Path(args.package)/f"step-{layer}.json",diagnostic)


def build_package(args):
    """Worker: NumPy and pinned GGUF reader; native quantization via nm-llm."""
    from gguf import GGUFReader
    cfg=json.loads(Path(args.config).read_text())
    root=Path(args.package)
    names=[f"blk.{l}.ffn_{p}.weight" for l in range(cfg["depth"]) for p in ("up","gate")]
    depth=cfg["depth"]
    original=Path(cfg["original_fp32"])
    with tempfile.TemporaryDirectory(dir=root) as td:
        staging=Path(td)
        corrected=staging/"corrected-f32.gguf"
        if cfg.get("sequential_corrected_fp32"):
            shutil.copyfile(cfg["sequential_corrected_fp32"],corrected)
            diagnostic=json.loads(Path(cfg["sequential_diagnostic"]).read_text())
        else:
            shutil.copyfile(original,corrected)
            reader=GGUFReader(corrected,"r+")
            if set(tensors(reader))!=set(names):
                raise ValueError("Expected original FP32 gate/up tensors only")
            inputs=load_captures(cfg)
            diagnostic=[]
            for layer in range(depth):
                diagnostic.extend(correct_layer(reader,inputs,cfg,layer))
                print(f"QEP correction {layer+1}/{depth}",flush=True)
            reader.data.flush()
            del reader
        quantize_variants(cfg,corrected,staging,range(depth),cfg["id"])
        # The production fallback and local reference remain the original
        # checkpoint's FP32 weights, not the propagated-error-corrected weights.
        transfer_weights(original,staging/"wfp32.gguf",names)
        deployment=staging/"deployment-qep.gguf"
        shutil.copyfile(cfg["stock_model"],deployment)
        if cfg["alpha"]!=0:
            transfer_weights(staging/"w4.gguf",deployment,names)
        if cfg.get("sequential_stock_sha256") and sha_file(deployment)!=cfg["sequential_stock_sha256"]:
            raise ValueError("Final sequentially corrected Q4 differs from the progressive stock model")
        output_names=["deployment-qep.gguf",*(name+".gguf" for name in WEIGHT_VARIANTS)]
        hashes={n:sha_file(staging/n) for n in output_names}
        for name in output_names:
            (staging/name).replace(root/name)
        atomic_json(root/"reconstruction.json",{"note":"FP32 reconstruction before requantization; not model perplexity",
                                                "projections":diagnostic})
        atomic_json(root/"qep-package.json",dict(schema=QEP_ABI,paper=QEP_PAPER,model=cfg["model"],
            id=cfg["id"],stock_sha256=cfg["stock_sha256"],reference_sha256=cfg["reference_sha256"],
            original_fp32_sha256=cfg["original_fp32_sha256"],calibration_sha256=cfg["calibration_sha256"],
            alpha=cfg["alpha"],damping=cfg["damping"],fit_samples=cfg["fit_samples"],check_samples=cfg["check_samples"],
            captures=cfg["capture_hashes"],assets=hashes,sequential=bool(cfg.get("sequential")),
            method=("sequentially refreshed stock W4 trajectory" if cfg.get("sequential") else "frozen upstream stock trajectory")
                   +", corrected gate/up weights, original FP32 reference/fallback"))


def training_text(args):
    if args.calibration_corpus:
        return args.calibration_corpus.read_text(encoding="utf-8")
    root=DEPS/"llm-datasets"
    target=root/"wiki.train.raw"
    with locked(root/"qep-train.lock"):
        if not target.is_file():
            with tempfile.TemporaryDirectory(dir=root) as td:
                archive=Path(td)/"train.zip"
                with urllib.request.urlopen(TRAIN_URL,timeout=60) as response,archive.open("wb") as f:
                    shutil.copyfileobj(response,f)
                with zipfile.ZipFile(archive) as z:
                    members=[n for n in z.namelist() if n.split("/")[-1]=="wiki.train.raw"]
                    if len(members)!=1:
                        raise ValueError("Missing or ambiguous WikiText-2 training split")
                    pending=Path(td)/"wiki.train.raw"
                    with z.open(members[0]) as r,pending.open("wb") as w:
                        shutil.copyfileobj(r,w)
                    pending.replace(target)
    return target.read_text(encoding="utf-8")


def fit(args):
    if (not 0<=args.alpha<=1 or not math.isfinite(args.damping) or args.damping<=0 or
        args.fit_windows<2 or args.check_windows<1 or args.tokens<4 or args.prefix<2 or
        args.prefix+args.tokens>args.context or not 1<=args.threads<=min(64,len(os.sched_getaffinity(0)))):
        raise ValueError("Invalid QEP calibration parameters")
    cfg=MODELS[args.model]
    if cfg["gguf_architecture"]!="qwen3" or not cfg.get("all_layers"):
        raise ValueError("QEP gate/up capture currently supports all-layer Qwen3")
    if not BINARY.is_file():
        raise FileNotFoundError("Run bash ./nm llm-build first")
    root=args.results.resolve()
    root.mkdir(parents=True,exist_ok=True)
    with locked(DEPS/"llm-run.lock"):
        reference,stock,assets=prepare(args.model)
        original_variants,_=prepare_variants(args.model,assets)
        original_fp32=original_variants/"wfp32.gguf"
        text=training_text(args)
        digest=hashlib.sha256(text.encode()).hexdigest()
        known_test=DEPS/"llm-datasets"/"wiki.test.raw"
        if known_test.is_file() and sha_file(known_test)==digest:
            raise ValueError("Do not fit QEP on held-out WikiText-2 test data")
        # Disjoint text halves of the TRAINING corpus; first windows of each
        # half are scored. Neither uses the adaptive validation prompt suite.
        lines=text.splitlines(keepends=True)
        if len(lines)<2:
            raise ValueError("QEP calibration corpus must have at least two text lines")
        midpoint=len(lines)//2
        # Avoid retokenizing the entire multi-megabyte training split for
        # every sequential block. Each half still contains ample text for
        # the requested disjoint windows, with exact token-count validation.
        partitions={
            "fit":"".join(lines[:midpoint])[:max(16384,args.fit_windows*(args.prefix+args.tokens+1)*16)],
            "check":"".join(lines[midpoint:])[:max(16384,args.check_windows*(args.prefix+args.tokens+1)*16)],
        }
        spec=dict(schema=QEP_ABI,model=args.model,width=cfg["hidden"],rows=cfg["intermediate"],depth=cfg["layers"],
                  stock_sha256=sha_file(stock),reference_sha256=sha_file(reference),
                  original_fp32_sha256=sha_file(original_fp32),calibration_sha256=digest,
                  fit_windows=args.fit_windows,check_windows=args.check_windows,tokens=args.tokens,prefix=args.prefix,
                  alpha=args.alpha,damping=args.damping,sequential=args.sequential,binary_sha256=sha_file(BINARY),context=args.context,
                  threads=args.threads,partitions={k:hashlib.sha256(v.encode()).hexdigest() for k,v in partitions.items()})
        mp=root/"fit-manifest.json"
        previous=json.loads(mp.read_text()) if mp.exists() else None
        if previous and previous!=spec:
            raise ValueError("QEP settings changed; use a new result directory")
        if (root/"qep-package.json").exists():
            if previous!=spec:
                raise ValueError("Missing matching QEP fit manifest")
            load_qep_package(root,args.model,stock,reference)
            print("Reusing verified QEP package:",root)
            return
        atomic_json(mp,spec)
        args.cpu_information=inventory()
        args.cpu_settings=dict(samples=4,wait_seconds=120,max_idle_busy=.20,max_external=.10,
                               max_steal=.05,min_memory_mib=1024,bad_intervals=3,retries=2,
                               interval=.5,numa_node=None,allow_busy=False)
        frozen=root/"cpu-allocation.json"
        requested=cpu_list(args.cpu_list) if args.cpu_list else None
        if frozen.is_file():
            prior=json.loads(frozen.read_text())["cpus"]
            if requested is not None and prior!=requested:
                raise ValueError("QEP capture mask changed; use a new directory")
            requested=prior
        args.cpus,preflight=initial_allocation(args,requested)
        atomic_json(frozen,dict(cpus=args.cpus,preflight=preflight,inventory=args.cpu_information))
        args.policy_key=hashlib.sha256(json.dumps([spec,args.cpus],sort_keys=True).encode()).hexdigest()
        captures,hashes={},{}
        for phase,windows in (("fit",args.fit_windows),("check",args.check_windows)):
            req=[request(f"qep-{phase}",partitions[phase],f"corpus-{windows}",prefix=args.prefix,tokens=args.tokens)]
            expected=None
            for arm,path in (("reference",reference),("stock",stock)):
                label=f"{phase}-{arm}"
                capture=root/(label+".bin")
                receipt=root/(label+"-capture.json")
                if receipt.is_file():
                    saved=json.loads(receipt.read_text())
                    if not capture.is_file() or sha_file(capture)!=saved["sha256"]:
                        raise ValueError("QEP capture was modified; use a new results directory")
                else:
                    # Prevent reused native traces without a completed capture.
                    run_dir=root/"runs"
                    for suffix in (".tsv",".json"):
                        old=run_dir/(label+suffix)
                        if old.exists():
                            raise ValueError("Incomplete prior capture; use a new result directory")
                cases,ops=native(args,root/"runs",label,path,"stock",req,
                                 extra=["--quiet-projections",1,"--detailed-trace",1,"--capture-ffn-inputs",capture])
                fingerprints=token_fingerprint(cases)
                if (ops or len(cases)!=windows or any(c["scored"]!=args.tokens or c["prefix"]!=args.prefix for c in cases)
                        or expected is not None and fingerprints!=expected):
                    raise ValueError("QEP activation sample positions do not match")
                expected=fingerprints
                size=16+windows*args.tokens*cfg["layers"]*(8+4*cfg["hidden"])
                if capture.stat().st_size!=size:
                    raise ValueError("QEP activation capture has wrong length")
                hashes[label]=sha_file(capture)
                captures[label]=str(capture)
                atomic_json(receipt,dict(sha256=hashes[label],fingerprints=fingerprints))
        # The toolchain normally lacks NumPy, but the existing model conversion
        # environment already provides it. Use that environment if needed.
        try:
            import numpy  # noqa: F401
            python=sys.executable
        except ImportError:
            python=str(model_python(convert=True))
        env={**os.environ,"PYTHONPATH":str(source_tree()/"gguf-py"),
             "OPENBLAS_NUM_THREADS":str(args.threads),"OMP_NUM_THREADS":str(args.threads),
             "MKL_NUM_THREADS":str(args.threads)}
        def worker_run(stage,config,pkg):
            subprocess.run(["taskset","-c",",".join(map(str,args.cpus)),python,str(Path(__file__).resolve()),
                            stage,"--config",str(config),"--package",str(pkg)],env=env,check=True)
        worker=dict(**spec,fit_samples=args.fit_windows*args.tokens,check_samples=args.check_windows*args.tokens,
                    captures=captures,capture_hashes=hashes,original_fp32=str(original_fp32.resolve()),
                    stock_model=str(stock.resolve()),binary=str(BINARY.resolve()))
        # Optional literal layer-sequential QEP: change upstream gate/up Q4
        # tensors, rerun matched stock teacher forcing, and correct next block.
        # Each layer's up/gate projections share the same normalized input.
        with tempfile.TemporaryDirectory(dir=root) as temporary:
            staging=Path(temporary)
            if args.sequential:
                working_fp32,working_stock=staging/"working-fp32.gguf",staging/"working-q4.gguf"
                shutil.copyfile(original_fp32,working_fp32)
                shutil.copyfile(stock,working_stock)
                diagnostics=[]
                for layer in range(cfg["layers"]):
                    current=dict(captures)
                    if layer:
                        for phase,windows in (("fit",args.fit_windows),("check",args.check_windows)):
                            label=f"sequential-{layer:02d}-{phase}"
                            file=staging/(label+".bin")
                            req=[request(f"qep-{phase}",partitions[phase],f"corpus-{windows}",
                                         prefix=args.prefix,tokens=args.tokens)]
                            cases,ops=native(args,staging/"runs",label,working_stock,"stock",req,
                                extra=["--quiet-projections",1,"--detailed-trace",1,"--capture-ffn-inputs",file])
                            expected=json.loads((root/(phase+"-reference-capture.json")).read_text())["fingerprints"]
                            actual={k:list(v) for k,v in token_fingerprint(cases).items()}
                            if ops or actual!=expected:
                                raise ValueError("Sequential QEP token positions differ from reference")
                            size=16+windows*args.tokens*cfg["layers"]*(8+4*cfg["hidden"])
                            if file.stat().st_size!=size:
                                raise ValueError("Sequential QEP capture is incomplete")
                            current[f"{phase}-stock"]=str(file)
                            hashes[label]=sha_file(file)
                    step={**worker,"captures":current,"layer":layer,"working_fp32":str(working_fp32),
                          "working_stock":str(working_stock)}
                    config=staging/"step-config.json"
                    atomic_json(config,step)
                    worker_run("_step",config,staging)
                    diagnostics.extend(json.loads((staging/f"step-{layer}.json").read_text()))
                    for key,path in current.items():
                        if path!=captures[key]:
                            Path(path).unlink()
                    print(f"Sequential QEP block {layer+1}/{cfg['layers']}",flush=True)
                diagnostic=staging/"diagnostics.json"
                atomic_json(diagnostic,diagnostics)
                worker.update(sequential_corrected_fp32=str(working_fp32),sequential_diagnostic=str(diagnostic),
                              sequential_stock_sha256=sha_file(working_stock))
            worker["id"]=hashlib.sha256(json.dumps([spec,hashes],sort_keys=True).encode()).hexdigest()
            worker["capture_hashes"]=hashes
            worker_path=staging/"worker.json"
            atomic_json(worker_path,worker)
            worker_run("_build",worker_path,root)
        load_qep_package(root,args.model,stock,reference)
        print("QEP package ready:",root)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",choices=MODELS,default="qwen3-0.6b")
    p.add_argument("--results",type=Path,required=True)
    p.add_argument("--threads",type=int,default=min(8,len(os.sched_getaffinity(0))))
    p.add_argument("--context",type=int,default=512)
    p.add_argument("--alpha",type=float,default=.5)
    p.add_argument("--damping",type=float,default=.01)
    p.add_argument("--fit-windows",type=int,default=16)
    p.add_argument("--check-windows",type=int,default=4)
    p.add_argument("--prefix",type=int,default=128)
    p.add_argument("--tokens",type=int,default=32)
    p.add_argument("--calibration-corpus",type=Path)
    p.add_argument("--sequential",action="store_true",help="Refresh upstream corrected Q4 activations after each block (slow)")
    p.add_argument("--cpu-list")
    p.add_argument("--cpu-recovery-seconds",type=float,default=600)
    return p


if __name__=="__main__":
    try:
        if sys.argv[1:2] in (["_build"],["_step"]):
            p=argparse.ArgumentParser()
            p.add_argument("--config",type=Path,required=True)
            p.add_argument("--package",type=Path,required=True)
            (build_package if sys.argv[1]=="_build" else sequential_step)(p.parse_args(sys.argv[2:]))
        else:
            fit(parser().parse_args())
    except (OSError,ValueError,RuntimeError,KeyError,subprocess.CalledProcessError) as e:
        print(e,file=sys.stderr)
        raise SystemExit(1)
