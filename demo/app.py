"""Application Gradio : python -m demo.app"""
import numpy as np, torch, gradio as gr
from src import generate as G
from src.masks import ellipse_mask

def by_class(model, name, seed):
    G.load()
    c = list(G.class_names.values()).index(name)
    x = G.synth(model, torch.full((8,), c), seed=int(seed))
    return [G.watermark(i) for i in x]

def by_mask(name, cx, cy, rx, ry, seed):
    G.load(mask=True)
    c = list(G.class_names.values()).index(name)
    m = ellipse_mask(cx, cy, rx, ry)
    x = G.synth_from_mask(m, c, n=4, seed=int(seed))
    return (m[0].numpy() * 255).astype(np.uint8), [G.watermark(i) for i in x]

def build():
    names = list(G.class_names.values())
    with gr.Blocks(title="Images synthétiques") as app:
        gr.Markdown("# Images dermatoscopiques SYNTHÉTIQUES\nNe pas utiliser pour un diagnostic.")
        with gr.Tab("Par classe"):
            model = gr.Radio(["cvae", "cgan"], value="cgan", label="Modèle")
            cls = gr.Dropdown(names, value=names[G.RARE_CLASS], label="Classe")
            seed = gr.Slider(0, 999, 0, step=1, label="Graine")
            out = gr.Gallery(columns=4)
            gr.Button("Générer").click(by_class, [model, cls, seed], out)
        with gr.Tab("Par masque"):
            cls2 = gr.Dropdown(names, value=names[G.RARE_CLASS], label="Classe")
            sliders = [gr.Slider(.2, .8, .5, label="x"), gr.Slider(.2, .8, .5, label="y"),
                       gr.Slider(.05, .45, .25, label="rayon x"), gr.Slider(.05, .45, .18, label="rayon y")]
            seed2 = gr.Slider(0, 999, 3, step=1, label="Graine")
            mask, out2 = gr.Image(label="Masque", height=200), gr.Gallery(columns=4)
            gr.Button("Générer").click(by_mask, [cls2, *sliders, seed2], [mask, out2])
    return app

if __name__ == "__main__":
    build().launch()
