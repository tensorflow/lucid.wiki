You're trying to use [Feature Visualization](https://distill.pub/2017/feature-visualization/) to visualize your model -- possibly with Lucid, or possibly your own implementation -- and it isn't working.

Sadly, this is a very common situation, and there's a lot of reasons why this happens. (Likely including reasons we don't know about!) This page documents some common reasons.

## Bad input range

This is the most common reason visualizations from a new model don't work.

When you train a model, in parameters fed into it have some valid range. Unfortunately, even within vision models, this can vary a great deal! Some models allow pixels to be in `(0, 1)`, `(-1, 1)` `(0, 255)`, `(-117, 255-117)` and other ranges.

Ideally, you'd find the correct range documented somewhere. Unfortunately, it often isn't explicitly documented. One trick is to look for a script to run inference on the graph and see what that is doing.

Failing this, it can also help to do 

## Lack of transformation robustness

If you're implementing feature visualization yourself, make sure to add robustness, starting with jitter. See [the section](https://distill.pub/2017/feature-visualization/#enemy-of-feature-vis) of Feature Visualization on this.

## Max-pooling layers

If you visualize right after a max-pooling layer, this often doesn't work. Instead, of features appearing in the way they were originally organized, you'll often see them get "pulled" into clumps, making the image vaguely nonsensical.

<img src="https://user-images.githubusercontent.com/61658/43932275-f694b230-9bf7-11e8-8c23-1f8e07215d01.png" width=800>

## Model trained on unrealistic distortions

<img src="https://user-images.githubusercontent.com/61658/43932294-0fd39eb4-9bf8-11e8-979a-3797bdd0feb3.png" width=700>

## Basis not meaningful


## Nonsensical polysemantic unit
