# How DigitNet works (plain-English notes)

## 1. The data
Each image is 8×8 = **64 numbers**, one per pixel, from 0 (black) to 1 (white ink). The label is the digit 0–9. There are 1,797 images, split into train (1,221), validation (216), and test (360). The test set is only used once, at the very end.

## 2. The forward pass (making a guess)
- **Dense layer:** `output = input @ W + b`. Every output is a weighted sum of every input. `W` and `b` are the numbers the network *learns*.
- **ReLU:** `max(0, x)`. Without a non-linearity, stacking Dense layers would collapse into one big linear function, and the network couldn't learn curvy decision boundaries.
- **Softmax:** turns the final 10 scores into probabilities that add up to 1. We subtract the largest score first so `exp()` doesn't overflow.

## 3. The loss (how wrong was the guess)
**Cross-entropy** = `−log(probability given to the correct digit)`. If the net is 99% sure of the right answer, the loss is about 0.01. If it gives the right answer 1%, the loss is about 4.6. It punishes confident wrong answers heavily.

## 4. Backpropagation (who is to blame)
Using the chain rule, each layer's `backward()` takes "how much did my output affect the loss" and computes:
- how much each of its **weights** affected the loss (used to update them), and
- how much its **input** affected the loss (passed back to the previous layer).

Key results:
- Dense: `dW = xᵀ · grad`, `db = sum(grad)`, `dx = grad · Wᵀ`
- ReLU: pass the gradient through where the input was > 0, otherwise 0
- Softmax + cross-entropy together: `grad = (probs − one_hot(y)) / N`, which is a nice simplification

## 5. Gradient checking (is the calculus right?)
For each weight, nudge it up and down by a tiny ε and measure how the loss changes: `(L(w+ε) − L(w−ε)) / 2ε`. This is slow but obviously correct. The tests require backprop to agree with it to about 1 part in a million.

## 6. Optimizers (how to update)
- **SGD + momentum:** step downhill, but keep some "velocity" from previous steps so it doesn't zig-zag.
- **Adam:** keeps a running average of the gradient (momentum) and of the squared gradient, so each weight gets its own adaptive step size. Bias correction fixes the fact that both averages start at zero. This is what `train.py` uses.

## 7. Fighting overfitting
- **Dropout:** randomly zero 20% of hidden activations during training so the net can't rely on any single neuron. It's turned off at test time ("inverted" dropout scales during training so nothing changes at inference).
- **Weight decay:** a small pull of every weight toward zero.
- **Augmentation:** randomly shift half the training images by one pixel. This was the biggest single improvement.
- **Best checkpoint:** keep the weights from the epoch with the best validation accuracy.

## 8. The demo
`train.py` exports `W` and `b` for each Dense layer to `weights.json`. The web page redoes the forward pass in JavaScript: matrix multiply, ReLU, and softmax. Dropout isn't needed at inference time.

## 9. Convolutions (the CNN)
A **Conv2D** layer slides a small 3×3 filter over the image. At each position it takes a weighted sum of the 9 pixels under it (times the number of input channels). Each filter learns to detect one pattern, like a horizontal edge or a curve. The first conv layer has 16 filters, so it produces 16 "feature maps" (you can see them in the demo).

- **Weight sharing:** the same 9 weights are used at every position. That's why a CNN has fewer parameters, and also why it still recognizes a pattern after it moves.
- **Padding:** we add a border of zeros so the output stays 8×8.
- **im2col:** instead of looping over every position, we copy each 3×3 patch into one row of a big matrix. Then the whole convolution is a single matrix multiply, `patches @ filtersᵀ`. Matrix multiplies are what CPUs and GPUs are best at.
- **Backward:** `dW = gradᵀ @ patches` (same idea as Dense). For the input gradient we do the reverse of im2col (**col2im**): each patch's gradient is added back onto the pixels it came from. Pixels shared by several patches get several contributions.

## 10. Max pooling
**MaxPool2D** keeps the largest value in each 2×2 block, which halves the height and width. It makes the network a bit less sensitive to exact position and cuts compute. In backward, only the element that was the max gets the gradient, because changing the others wouldn't change the output.

## 11. The ablation study
An **ablation** turns features on and off to see which ones matter. We trained 4 versions (MLP or CNN, with or without augmentation), each on 5 different random seeds, and report the mean ± standard deviation. One seed can be lucky: our first "99.2%" was a good seed, and the average is 98.6%.

We also tested on digits **shifted by 1 or 2 pixels**. Clean accuracy was about the same for every version, but shifted accuracy showed big differences. The MLP fell to 35% after a 1-pixel shift because it memorizes exact pixel positions. The CNN held up better because of weight sharing. Augmentation helped both the most.

## 12. int8 quantization
Weights are normally 32-bit floats (4 bytes each). **Quantization** stores them as 8-bit integers from −127 to 127, plus one float **scale** per weight matrix: `w ≈ q × scale`, where `scale = max(|w|) / 127`. That's 4× less memory. The rounding error is at most half a step (`scale / 2`), which is small enough that none of the test predictions changed. Real deployments (phones, GPUs with int8 tensor cores) use the same idea to run models faster and cheaper.

## 13. Parameters vs compute
The CNN has fewer parameters than the MLP but is about 40× slower. Every conv weight is used at all 64 positions (and all 16 positions at the second layer), so the number of multiply-adds is much larger than the number of weights. Parameter count tells you memory; FLOPs tell you speed.
