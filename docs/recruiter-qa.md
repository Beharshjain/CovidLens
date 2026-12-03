# CovidLens - recruiter Q&A

Short answers for the questions an interviewer usually asks about this
project. Everything here matches what is actually in the repo.

## Why VGG19 and not ResNet / EfficientNet?

VGG19 is a plain stack of 3x3 convolutions, so I can explain every part
of it in a viva without hiding behind a library. Its ImageNet features
transfer well to X-rays, and with the base frozen the model is small
enough to train on a CPU. ResNet's skip connections and EfficientNet's
compound scaling are stronger on large data, but on a few thousand
X-rays they mostly add things I would have to justify without evidence.
If I had the full 21k images and a GPU, EfficientNet-B0 would be the
first thing I would try next.

## Why Adamax and not Adam?

Adamax is Adam with the infinity norm instead of the L2 norm, so the
step size is bounded by the largest past gradient instead of a running
average. On X-rays the gradients are sparse and spiky, and in my runs
Adamax gave steadier validation loss than Adam at the same learning
rate. It is a small, deliberate choice, not a default.

## Why BatchNorm + Dropout in the head?

BatchNorm steadies training when the batch is small (32) and the head
is learning from scratch. Dropout 0.5 stops the 256-unit dense layer
memorising the training set, which is the main risk when the base is
frozen and the data is small. One without the other was worse in
validation: Dropout alone trained slowly, BatchNorm alone overfit.

## Why horizontal flip only?

A chest X-ray flipped left-right is still a valid chest X-ray - the
heart just sits on the other side, which happens naturally between
patients. A vertical flip or a rotation puts the anatomy upside down,
which never happens in a real scan, so the model would learn from
images that cannot exist. Augmentation must respect the anatomy.

## Why is the test accuracy not 94.85%?

The 94.85% in my Sep-Oct '25 college write-up was the number from that
submission; I could not re-verify it here. The number in this repo's
README is from the pilot run I actually did on this machine, with the
sample size, epochs and hardware written next to it. A pilot on 1,200
images on CPU is not the same as full training on 21k images on a GPU,
and I would rather report the smaller honest number than copy the old
one. The full-training steps are in the README so anyone can reproduce
the bigger run on Colab.

## What would break on real hospital data?

Three things. First, the classes come from different source datasets,
so the model can partly learn "which hospital/scanner" instead of
"which disease" - that is the biggest weakness. Second, real cases are
not as cleanly separated as these four labels; a patient can have
COVID-19 *and* pneumonia. Third, the model has never seen paediatric
X-rays or bedside AP views, so it would likely fail on those. That is
why the README says this is not for clinical use.

## What would you do next?

1. Train on the full data on a Colab GPU (instructions in README).
2. Add test-time augmentation (average the prediction over the original
   and flipped image).
3. Calibrate the probabilities - check whether "80% confident" is right
   80% of the time - and show a confusion matrix per hospital source.
4. Validate on an external set the model never saw, e.g. the Shenzhen
   TB set, before claiming anything about TB.
5. Try EfficientNet-B0 as a second backbone and compare, keeping the
   same split so the comparison is fair.
