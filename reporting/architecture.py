"""Draw the final inference path for the paper and repository."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def draw():
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0, 10), ylim=(0, 6))
    ax.axis('off')
    navy, teal = '#18354b', '#00695e'
    ax.text(.35, 5.54, 'UAF-Net', size=19, weight='bold', color=navy)
    ax.text(9.65, 5.56, '4× multicoil knee MRI', ha='right', size=12, color=teal)
    rows = [
        ('Input', 'Masked multicoil k-space', 'Estimate coil sensitivities from central calibration lines.'),
        ('Backbone', 'Four unrolled stages', 'Frequency guidance, variance gating and conjugate-gradient updates'),
        ('Refinement', 'Coil sensitivity correction and eight updates', 'Update coil maps and form five feature channels per slice.'),
        ('Attention', 'Five-slice attention and fusion', 'Fuse five slices to predict the center slice in each orientation.'),
        ('Final output', 'Magnitude reconstruction', 'Undo the flips and average the four aligned predictions.'),
    ]
    for i, (label, title, desc) in enumerate(rows):
        y = 4.81-i*1.04
        color = navy if i < 3 else teal
        ax.add_patch(FancyBboxPatch((.35,y-.39), 9.3,.78, boxstyle='round,pad=0.01,rounding_size=.08',
                                    facecolor='#eff4f8' if i<3 else '#e1f4ee',edgecolor='none'))
        ax.text(.55,y,label,va='center',weight='bold',size=11,color=color)
        ax.text(2.48,y+.14,title,va='center',weight='bold',size=12,color=color)
        ax.text(2.48,y-.15,desc,va='center',size=9.6,color=navy)
        if i<4:
            ax.annotate('',(5,y-.66),(5,y-.38),arrowprops=dict(arrowstyle='-|>',color=color,lw=1.4))
    fig.savefig(Path('publication/figures/uaf-net-architecture.png'), dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    draw()
