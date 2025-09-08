import torch
import torch.nn as nn
import torchvision.models as tvmodels

class SEBlock(nn.Module):
    def __init__(self, ch, reduction=4):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(ch, ch // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(ch // reduction, ch),
            nn.Sigmoid()
        )
    def forward(self, x):
        b, c, _, _ = x.shape
        y = self.pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y

class SimpleAttention(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.att = nn.Conv2d(ch, 1, kernel_size=1)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        w = self.sigmoid(self.att(x))
        return x * w

class ShuffleBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel):
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, kernel_size=kernel, padding=kernel//2, groups=in_ch, bias=False)
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
    def forward(self, x):
        x = self.dw(x)
        x = self.pw(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class CNNFromSpec(nn.Module):
    def __init__(self, spec, in_ch=3, num_classes=3, use_depthwise=False, dropout=0.0):
        """
        spec: list of tuples (out_ch, kernel, pool_flag, block_type)
        block_type: "basic", "shuffle", "se", "att"
        """
        super().__init__()
        layers = []
        cur_ch = in_ch
        for tup in spec:
            if len(tup) == 3:
                out_ch, kernel, pool = tup
                block_type = "basic"
            else:
                out_ch, kernel, pool, block_type = tup

            padding = kernel // 2
            if block_type == "shuffle":
                layers.append(ShuffleBlock(cur_ch, out_ch, kernel))
            elif block_type == "se":
                layers.append(nn.Conv2d(cur_ch, out_ch, kernel_size=kernel, padding=padding, bias=False))
                layers.append(nn.BatchNorm2d(out_ch))
                layers.append(SEBlock(out_ch))
                layers.append(nn.ReLU(inplace=True))
            elif block_type == "att":
                layers.append(nn.Conv2d(cur_ch, out_ch, kernel_size=kernel, padding=padding, bias=False))
                layers.append(nn.BatchNorm2d(out_ch))
                layers.append(SimpleAttention(out_ch))
                layers.append(nn.ReLU(inplace=True))
            elif use_depthwise:
                layers.append(nn.Conv2d(cur_ch, cur_ch, kernel_size=kernel, padding=padding, groups=cur_ch, bias=False))
                layers.append(nn.BatchNorm2d(cur_ch))
                layers.append(nn.ReLU(inplace=True))
                layers.append(nn.Conv2d(cur_ch, out_ch, kernel_size=1, bias=False))
                layers.append(nn.BatchNorm2d(out_ch))
                layers.append(nn.ReLU(inplace=True))
            else:
                layers.append(nn.Conv2d(cur_ch, out_ch, kernel_size=kernel, padding=padding, bias=False))
                layers.append(nn.BatchNorm2d(out_ch))
                layers.append(nn.ReLU(inplace=True))
            if pool:
                layers.append(nn.MaxPool2d(2))
            if dropout > 0.0:
                layers.append(nn.Dropout2d(dropout))
            cur_ch = out_ch
        self.features = nn.Sequential(*layers)
        self.avgpool = nn.AdaptiveAvgPool2d((1,1))
        self.classifier = nn.Linear(cur_ch, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)            # [B, C, 1, 1]
        x = torch.flatten(x, 1)        # [B, C]
        x = self.classifier(x)
        return x

# === Pretrained backbone helpers ===

def get_resnet50(num_classes=3, pretrained=False):
    if pretrained:
        try:
            model = tvmodels.resnet50(weights=tvmodels.ResNet50_Weights.IMAGENET1K_V1)
        except Exception:
            model = tvmodels.resnet50(pretrained=True)
    else:
        model = tvmodels.resnet50(weights=None)
    in_feat = model.fc.in_features
    model.fc = nn.Linear(in_feat, num_classes)
    return model

def get_mobilenet_v2(num_classes=3, pretrained=False):
    if pretrained:
        try:
            model = tvmodels.mobilenet_v2(weights=tvmodels.MobileNet_V2_Weights.IMAGENET1K_V1)
        except Exception:
            model = tvmodels.mobilenet_v2(pretrained=True)
    else:
        model = tvmodels.mobilenet_v2(weights=None)
    model.classifier[-1] = nn.Linear(model.last_channel, num_classes)
    return model
