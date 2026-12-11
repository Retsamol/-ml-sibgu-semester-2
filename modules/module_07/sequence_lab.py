"""Опыты с состоянием рекуррентной сети и генерацией букв."""

import torch
from torch import nn
from torch.nn import functional as F


def recurrent_example(sequences=((2., 6.), (6., 2.))):
    """Вернуть последнее состояние для каждой последовательности одной длины."""
    rnn = nn.RNN(1, 1, nonlinearity="relu", batch_first=True, bias=False)
    with torch.no_grad():
        rnn.weight_ih_l0.fill_(0.5)
        rnn.weight_hh_l0.fill_(0.5)
        states, _ = rnn(torch.tensor(sequences, dtype=torch.float32).unsqueeze(-1))
    return states[:, -1, 0].tolist()


def train_generator():
    """Научить сеть предсказывать очередную букву в трёх учебных строках."""
    rnn = nn.RNN(3, 8, batch_first=True)
    head = nn.Linear(8, 3)
    tokens = torch.tensor([[0, 1, 2, 0], [1, 2, 0, 1], [2, 0, 1, 2]])
    inputs = F.one_hot(tokens[:, :-1], 3).float()
    targets = tokens[:, 1:]
    optimizer = torch.optim.Adam([*rnn.parameters(), *head.parameters()], lr=0.05)
    for _ in range(25):
        optimizer.zero_grad()
        features, _ = rnn(inputs)
        logits = head(features)
        loss = F.cross_entropy(logits.reshape(-1, 3), targets.reshape(-1))
        loss.backward()
        optimizer.step()
    return rnn.eval(), head.eval()


@torch.no_grad()
def generate(rnn, head, start, steps, temperature=None, seed=7):
    """Продолжить строку. Номера 0, 1, 2 соответствуют буквам А, Б, В."""
    if start not in range(3) or steps < 0 or temperature is not None and temperature <= 0:
        raise ValueError("Начальный символ, число шагов или температура вне допустимых значений")
    token = start
    output = [token]
    state = None
    generator = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        inputs = F.one_hot(torch.tensor([[token]]), 3).float()
        features, state = rnn(inputs, state)
        logits = head(features[0, 0])
        token = (logits.argmax().item() if temperature is None else
                 torch.multinomial((logits / temperature).softmax(0), 1, generator=generator).item())
        output.append(token)
    return "".join("АБВ"[token] for token in output)


def main():
    torch.manual_seed(7)
    torch.set_num_threads(1)
    print("Последние состояния для 2, 6 и 6, 2:", recurrent_example())
    network, head = train_generator()
    print("Буква с наибольшей оценкой:", generate(network, head, start=0, steps=6))
    print("Случайный выбор при температуре 3:",
          generate(network, head, start=0, steps=6, temperature=3, seed=7))


if __name__ == "__main__":
    main()
