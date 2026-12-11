"""Заготовка для локализации условного глаза на синтетической сетке.

Запуск: python modules/module_07/lecture/eye_project.py
"""

import torch
from torch import nn
from torch.nn import functional as F


EYE = torch.tensor([[0., 1., 0.], [1., 0., 1.], [0., 1., 0.]])
OTHER = torch.tensor([[1., 1., 1.], [0., 0., 0.], [0., 0., 0.]])


def scene(x, y, eye=True, contrast=1.):
    if not (0 <= x <= 9 and 0 <= y <= 9 and 0 <= contrast <= 1):
        raise ValueError("Начало окна должно быть в пределах 0–9, яркость в пределах 0–1")
    image = torch.zeros(12, 12)
    image[y:y + 3, x:x + 3] = contrast * (EYE if eye else OTHER)
    return image


def train_detector():
    torch.manual_seed(7)
    torch.set_num_threads(1)
    cases = [(x, y, eye) for x in (0, 2, 5, 8) for y in (1, 4, 7) for eye in (False, True)]
    images = torch.stack([scene(x, y, eye) for x, y, eye in cases])[:, None]
    targets = torch.zeros(len(cases), 1, 10, 10)
    for index, (x, y, eye) in enumerate(cases):
        targets[index, 0, y, x] = eye
    net = nn.Sequential(nn.Conv2d(1, 8, 3), nn.ReLU(), nn.Conv2d(8, 1, 1))
    optimizer = torch.optim.Adam(net.parameters(), lr=0.04)
    for _ in range(100):
        optimizer.zero_grad()
        logits = net(images)
        loss = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=torch.tensor(25.0))
        loss.backward()
        optimizer.step()
    return net.eval()


@torch.no_grad()
def response_map(model, image):
    return model(image[None, None])[0, 0].sigmoid()


if __name__ == "__main__":
    network = train_detector()
    print(response_map(network, scene(4, 5)).shape)
