import torch
import time

def measure_model_complexity(model, input_size=(3,128,128), device="cpu"):
    """
    Returns (flops, params, mem_bytes).
    Uses ptflops or thop as fallback; returns -1 if not available.
    """
    model = model.to(device)
    try:
        from ptflops import get_model_complexity_info
        macs, params = get_model_complexity_info(model, input_size, as_strings=False, print_per_layer_stat=False)
        flops = float(macs)
    except Exception:
        try:
            from thop import profile
            dummy = torch.randn(1, *input_size).to(device)
            flops, params = profile(model, inputs=(dummy,), verbose=False)
        except Exception:
            params = sum(p.numel() for p in model.parameters())
            flops = -1.0
    mem_bytes = sum(p.numel() for p in model.parameters()) * 4
    return float(flops), int(params), int(mem_bytes)

def print_model_summary(model, input_size=(3,128,128), device="cpu"):
    try:
        from torchsummary import summary
        model = model.to(device)
        summary(model, input_size)
    except Exception as e:
        print("torchsummary not available:", e)
        print(model)

def measure_inference_time(model, dataloader, device="cpu", warmup=1, repeats=1):
    """
    Measure average inference time per sample (seconds).
    - warmup: number of warm-up batches to skip measurement (for GPU warmup).
    - repeats: run whole dataset repeats times to average.
    Returns avg_time_per_sample (sec).
    """
    model = model.to(device)
    model.eval()
    total_time = 0.0
    total_samples = 0
    with torch.no_grad():
        # warmup
        it = iter(dataloader)
        for _ in range(warmup):
            try:
                xb, _ = next(it)
                xb = xb.to(device)
                _ = model(xb)
            except StopIteration:
                break
        for r in range(repeats):
            for xb, _ in dataloader:
                xb = xb.to(device)
                t0 = time.time()
                _ = model(xb)
                torch.cuda.synchronize() if device != "cpu" and torch.cuda.is_available() else None
                t1 = time.time()
                batch_time = t1 - t0
                batch_size = xb.size(0)
                total_time += batch_time
                total_samples += batch_size
    avg = total_time / total_samples if total_samples>0 else float('inf')
    return avg

def export_onnx(model, sample_input, onnx_path="model.onnx", num_classes=3, dynamic_batch=True):
    """
    Xuất model sang ONNX, mặc định fold BatchNorm nếu model.eval().
    """
    model.eval()
    torch.onnx.export(
        model, sample_input, onnx_path,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}} if dynamic_batch else None,
        opset_version=12
    )
    print(f"Exported model to {onnx_path}")

def onnx_infer(onnx_path, sample_input):
    """
    Chạy inference bằng ONNXRuntime, trả về output numpy.
    """
    try:
        import onnxruntime
    except ImportError:
        raise RuntimeError("onnxruntime not installed!")
    ort_session = onnxruntime.InferenceSession(onnx_path)
    ort_inputs = {'input': sample_input.cpu().numpy()}
    ort_outs = ort_session.run(None, ort_inputs)
    return ort_outs[0]