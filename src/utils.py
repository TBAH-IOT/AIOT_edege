import torch
import time
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

def measure_model_complexity(model, input_size=(3,128,128), device="cpu"):
    """
    Trả về (flops, params, mem_bytes).
    Hỗ trợ NAS block: basic, se, shuffle, att.
    Thử đo bằng thop trước, fallback ptflops, nếu vẫn fail trả về -1
    """
    model = model.to(device)
    flops = -1.0
    params = sum(p.numel() for p in model.parameters())
    mem_bytes = params * 4  # giả sử float32

    dummy_input = torch.randn(1, *input_size).to(device)

    # Thử thop
    try:
        from thop import profile
        flops, _ = profile(model, inputs=(dummy_input,), verbose=False)
    except Exception as e:
        # fallback ptflops
        try:
            from ptflops import get_model_complexity_info
            macs, _ = get_model_complexity_info(
                model, input_size, as_strings=False, print_per_layer_stat=False
            )
            flops = float(macs)
        except Exception as e2:
            print("[WARNING] Cannot measure FLOPs:", e, e2)
            flops = -1.0

    return float(flops), int(params), int(mem_bytes)


def print_model_summary(model, input_size=(3,128,128), device="cpu"):
    """In summary model"""
    try:
        from torchsummary import summary
        model = model.to(device)
        summary(model, input_size)
    except Exception as e:
        print("torchsummary not available:", e)
        print(model)


def measure_inference_time(model, dataloader, device="cpu", warmup=1, repeats=1):
    """
    Đo thời gian inference trung bình mỗi sample.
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
        # đo chính thức
        for _ in range(repeats):
            for xb, _ in dataloader:
                xb = xb.to(device)
                t0 = time.time()
                _ = model(xb)
                if device != "cpu" and torch.cuda.is_available():
                    torch.cuda.synchronize()
                t1 = time.time()
                total_time += t1 - t0
                total_samples += xb.size(0)
    return total_time / total_samples if total_samples > 0 else float('inf')


def export_onnx(model, sample_input, onnx_path="model.onnx", dynamic_batch=True):
    """
    Xuất model sang ONNX.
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


def save_checkpoint(model, optimizer, epoch, path="checkpoint.pth"):
    """
    Lưu checkpoint PyTorch
    """
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
    }, path)
    print(f"Checkpoint saved to {path}")


def load_checkpoint(model, optimizer=None, path="checkpoint.pth", device="cpu"):
    """
    Load checkpoint PyTorch
    """
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    epoch = checkpoint.get('epoch', 0)
    print(f"Checkpoint loaded from {path}, epoch={epoch}")
    return model, optimizer, epoch
