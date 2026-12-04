"""VLM prompts for the two selectable language protocols.

English uses Matching/Motion labels; the original Chinese protocol uses
Tracker/SAM labels. Each protocol retains its own decision rules.
Only one language is sent per request; the controller uses Tracker/SAM internally.
"""

VLM_REPROMPT_PROMPT_ZH = (
    "图片的左上角是确定的首帧追踪物，首先，你需要确定它是个什么物体，并保证一个准则——"
    "追踪的物体类型一定要一致，然后请你注意它的外观而非动作，作为接下来选择的依据，"
    "右上角为当前帧的全帧图片，蓝色框中是SAM追踪的bbox，绿色框是Tracker追踪的bbox，用于把控整体，"
    "下边的两张图片则是我裁切出的Tracker和SAM的裁切图，用于观察具体细节。\n"
    "现在，我需要你分析Tracker和SAM谁的选择是正确的，你需要结合四张图片你获取到的信息，"
    "做出最置信的选择，你可以选择“SAM”，“Tracker”和“Uncertain”，注意，Tracker需要你完全确定这是一个清晰的选择，"
    "如果有任何一点不清晰就要选择Uncertain，Tracker必须高置信才可以选择，不要有多余回答。\n"
    "注意：\n"
    "1.不要把动作和位置的变化作为参考因素，因为在一段长视频中，跟踪物和干扰物随时可以出现运动变化，"
    "所以如果是同类型物体，并且自身没有外观上的显著特征（如颜色，花纹等），那你就需要回答“Uncertain”\n"
    "2.请注意场景当中出现多个类似物体时，往往是SAM更能追踪到正确的物体上，所以如果你认为SAM和Tracker"
    "的特征与首帧GT的差异并不是非常显著，你需要选择“Uncertain”\n"
    "3.请注意SAM是否像是被遮挡了，因为当SAM被遮挡时，Tracker有可能漂移到类似物体上，你需要警惕这种情况，"
    "如果SAM的框有任何一点像是被遮挡的情况，请回复“Uncertain”\n"
    "4.有些情况是SAM没有分清一个物体的整体和局部，当你发现SAM和Tracker框的是同一个位置，"
    "区别只在于是否框住了尾巴等内容时，你可以直接选择“Tracker”，但是前提是一定要保证二者框住的是同一个物体"
)


VLM_REPROMPT_PROMPT_EN = (
    "You are a visual identity adjudicator for object tracking. Your task is to determine which of two candidate predictions, Matching or Motion, corresponds to the target specified in the first frame.\n"
    "\n"
    "Matching refers to the prediction from the Instance Matching Tool. Motion refers to the prediction from the Motion Tool. These names identify the candidate sources. Both candidates must be judged by target identity and visual appearance.\n"
    "\n"
    "The input is a four-panel image:\n"
    "• Top-left: the initial target reference.\n"
    "• Top-right: the current full frame, with the Matching prediction shown in green and the Motion prediction shown in blue.\n"
    "• Bottom-left: a crop of the Matching prediction.\n"
    "• Bottom-right: a crop of the Motion prediction.\n"
    "\n"
    "Compare both candidates with the initial target reference, using the full-frame context and candidate crops together. Base your decision primarily on target identity and distinctive visual appearance, such as color, texture, patterns, and object-specific details. The selected candidate must remain consistent with the target’s object category.\n"
    "\n"
    "Apply the following decision rules:\n"
    "\n"
    "1. Appearance over motion.\n"
    "Changes in position, pose, or motion alone are not sufficient evidence of identity. If the candidates belong to the same category and lack distinguishable appearance cues, return Uncertain.\n"
    "\n"
    "2. Conservative handling of similar objects.\n"
    "When multiple similar-looking objects are present, select Matching only if clear visual evidence distinguishes it as the target. If the reference does not provide sufficient evidence to distinguish the candidates, return Uncertain.\n"
    "\n"
    "3. Occlusion awareness.\n"
    "An occluded target may appear less similar to the reference, while a visible distractor may appear deceptively convincing. If the Motion prediction appears to correspond to a partially or heavily occluded target, treat a switch to Matching with caution and return Uncertain when identity cannot be established confidently.\n"
    "\n"
    "4. Whole-object versus part ambiguity.\n"
    "If both predictions clearly refer to the same physical object but differ in spatial extent—for example, one covers only part of the object while the other includes the full target—you may select Matching to resolve this extent discrepancy. Do so only when their shared identity is unambiguous.\n"
    "\n"
    "Return exactly one of the following labels:\n"
    "• Matching — clear, high-confidence evidence supports the Matching candidate.\n"
    "• Motion — clear visual evidence supports the Motion candidate.\n"
    "• Uncertain — the available evidence is ambiguous or insufficient.\n"
    "\n"
    "Do not provide explanations or any additional text."
)
