from tinygrad import Tensor
from tinygrad.nn.state import get_parameters

def train_step(model, x_batch, y_batch, lr):
    # 1. Get model parameters
    params = get_parameters(model)

    # 2. Enable gradient tracking and reset gradients
    for p in params:
        p.requires_grad = True
        p.grad = None

    # 3. Forward pass
    logits = model(x_batch)

    # 4. Compute loss
    loss = logits.sparse_categorical_crossentropy(y_batch)

    # 5. Backward pass
    loss.backward()

    # 6. Update parameters
    for p in params:
        p.assign(p.detach() - lr * p.grad)

    # 7. Realize updates
    Tensor.realize(*params)

    return loss.item()