```
SaTML27 Paper #105 Reviews and Comments
===========================================================================
Paper #105 ImagePatriot: Distribution-Based Image Immunization Against
Malicious Diffusion Editing


Review #105A
===========================================================================

Overall merit
-------------
2. Weak reject

Reviewer confidence
-------------------
2. Fairly confident

Paper summary
-------------
This paper proposes ImagePatriot, an image immunization approach that perturbs an image to disrupt any edit attempts from generative models. ImagePatriot manipulates the Gaussian latent distribution predicted by a diffusion model’s VAE encoder. It introduces cross-entropy minimizing and maximizing objectives and evaluates their image quality and resistance to editing using InstructPix2Pix and FLUX.1-Kontext-dev.

Novelty and interest
--------------------
1. Published before or openly known

Comments on novelty and interest
--------------------------------
At least three important related works are missing. In particular, [1] is very, very similar to this paper. 

[1] Zhongliang Guo, Chun Tong Lei, Lei Fang, Shuai Zhao, Yifei Qian, Jingyu Lin, Zeyu Wang, Cunjian Chen, Ognjen Arandjelović, and Chun Pong Lau. "A gray-box attack against latent diffusion model-based image editing by posterior collapse." IEEE Transactions on Information Forensics and Security 20 (2025): 12918-12933.

[2] Ruoxi Chen, Haibo Jin, Yixin Liu, Jinyin Chen, Haohan Wang, and Lichao Sun. "Editshield: Protecting unauthorized image editing by instruction-guided diffusion models." In European Conference on Computer Vision, pp. 126-142. Cham: Springer Nature Switzerland, 2024.

[3] Aniruddha Bala, Rohit Chowdhury, Rohan Jaiswal, and Siddharth Roheda. "DCT-Shield: a robust frequency domain defense against malicious image editing." In 2025 IEEE/CVF International Conference on Computer Vision (ICCV), pp. 18876-18884. IEEE, 2025.

Writing quality
---------------
2. Major but fixable issues in writing

Comments on writing quality
---------------------------
I noticed a good number of errors or awkward language: 

"Can our approach generalized to different diffusion models architectures?" 

"DiT operates .... and predict" 

"with a strong understanding of and following the"

Experimental methodology
------------------------
2. Fixable mistakes in methodology

Comments on experimental methodology
------------------------------------
I'm concerned about the main assessment metrics. In fact, an edited image could significantly differ from a "successful attack", but still makes another successful attack. Please see my detailed comments.

Technical soundness
-------------------
3. The paper is technically sound

Comments on technical soundness
-------------------------------
This paper proposes ImagePatriot, an image immunization approach that perturbs an image to disrupt any edit attempts from generative models. ImagePatriot manipulates the Gaussian latent distribution predicted by a diffusion model’s VAE encoder. It introduces cross-entropy minimizing and maximizing objectives and evaluates their image quality and resistance to editing using InstructPix2Pix and FLUX.1-Kontext-dev. 

My main concern is that the novelty of ImagePatriot is not sufficiently clarified in the context of the literature, especially against several closely related prior work. In particular, Guo et al., “A Gray-box Attack against Latent Diffusion Model-based Image Editing by Posterior Collapse” (IEEE TIFS, 2025), already propose protecting images by directly manipulating the VAE encoder’s predicted Gaussian distribution. Their approach introduces both PCA− and PCA+ through KL minimization and maximization, requiring access only to the encoder. This work appears to significantly overlap with ImagePatriot’s core contribution of implementing immunization as distribution-level optimization with two complementary goals. PCA uses KL divergence, and ImagePatriot’s cross-entropy objectives appear to be exactly equivalent to particular KL objectives. The difference is probably KL direction and the reference distribution. However, ImagePatriot neither cites this work nor compares against it.  

I also noticed two additional missing citations: (1) EditShield (ECCV 2024) maximizes displacement from the original image's VAE representation, which is quite relevant to Hmax. (2) DCT-Shield (ICCV 2025) uses encoder-based optimization in the frequency domain to improve the balance between image quality and editing protection. The authors need to further articulate the novelty of this work considering these closely related references and empirically compare ImagePatriot with them (at least PCA). 

Besides the missing references, my other concern is how we should evaluate whether ImagePatriot actually prevents the malicious editing behavior, as described in the motivation. The paper evaluates protection effectiveness mainly by comparing an edited clean image with an edited immunized image, and interpreting lower similarity as stronger protection. However, a generative editor can produce two very different images while they both satisfy the attacker’s request. For example, changes in composition, background details, pose, lighting, or object location can all reduce similarity without preventing the harmful manipulation. I would at least expect some kind of user study to assess the real human-perceived success rate of the defense.

Do you think this submission raises ethical concerns?
-----------------------------------------------------
1. No



Review #105B
===========================================================================

Overall merit
-------------
3. Weak accept

Reviewer confidence
-------------------
2. Fairly confident

Paper summary
-------------
The paper proposes ImagePatriot, an image framework that proposes a robustness improvement against diffusion-based perturbations without compromising high quality. It targets the gap that similar approaches leave open in terms of: i) generalizing of other types of images including personal images and ii) maintaining the balance of robustness and quality. 

They propose two distribution-based attacks namely cross-entropy min (H_min) and cross-entropy max (H_max), which focuses on the distribution predicted by the image encoder as opposed to optimize over sampled latent vectors. 

They argue that this approach allows them to disrupt subsequent edits from latent diffusion models more effectively as the resulting sampled latent vectors lack enough semantic information about the original image.

Novelty and interest
--------------------
2. New contribution of low importance

Comments on novelty and interest
--------------------------------
The approach combining the two distribution-based attacks appears to be novel compared with the Related Work in accordance with the author's revision. The approach makes an effort to keep a careful balance between robustness and preventing adversarial perturbations. Moreover, they provide a masking feature that is biased towards quality, compromising slightly robustness. 

The evaluation show that the author's maskless defense outperforms current approaches whereas for masked defense the scores are disputed. It may be useful to also have high quality images accessible either at a higher resolution in the appendix or downloadable via an external link. It seems that the qualitative results are hard to evaluate without higher image resolution.

Writing quality
---------------
3. Adequate writing with minor issues

Comments on writing quality
---------------------------
The overall writing of the paper is well done in my opinion. The article is clear enough when explaining their approach and provides an evaluation across two different diffusion models with multiple images. Some points to consider addressing in case useful: 
- Section III - Preliminary seems like an extension of the Related Work and can be either included there or reframed as Background or a subsection of the Methodology since it's laying out the language and concepts that will be explored in the article. 
- Section III b) - "Given aN clean image x.." revise typo 
- Section IV can be renamed to IV. ImagePatriot or just Methodology and consider revising whether to start with a sub-section A. right after the header 
- Section IV d) - Consider Moving the Formulation of the proposed attacks to the Appendix
- Section V can also be renamed into Evaluation 
- If you're publishing the actual code there is less need for an Algorithm description but both are fine 
- Section V - Consider moving the research questions at the beginning, maybe even intro or initial sections 
- Section V - "how effective ARE our approach" review typo

Experimental methodology
------------------------
3. Methodology is solid

Comments on experimental methodology
------------------------------------
The methodology seems to be straightforward. The evaluation proposes using an epsilon = 8 as the "magic value" however there seems to be an opportunity to provide a more extensive evaluation using lower values (higher quality) and higher values (more robust), providing specific examples such as human images vs objects vs animals and eventually distill the most suitable values for each category. Or is the epsilon generalizable enough across multiple types of images?

Technical soundness
-------------------
3. The paper is technically sound

Comments on technical soundness
-------------------------------
I believe the technical aspect is fine, there are a few suggestions to consider already shared on the writing quality section. Additionally, I would consider exploring further the visualization of the impact. It seems that the comparison between the attacks is briefly mentioned in page 9. Moreover, the Experiment sections seems to include a mix of methodology and Evaluation. Perhaps would be useful to split them out accordingly or make the separation cleaner which may increase the readability on the eval results. 
Also, the research questions may include the generalization against attacks but also within categories of images. And consider properly answering them as I am missing that in the text too.

Do you think this submission raises ethical concerns?
-----------------------------------------------------
1. No

Additional comments for authors
-------------------------------
The approach is interesting and the evaluation around the existing methods seems to be generally positive to positioning our approach. Nonetheless, I believe there are some points around the evaluation that would be interesting to revise: 

- Figure 5) - The image is clear however the comparison of Original vs Immunized within the same bar may be worth revising. Perhaps a table is more useful for similarity scores. 
- I understand the idea is to address one of the gaps from the existing work that the some of the approaches do not generalize well across different types of images. However, while you can show generalization you can also provide a visual cue of where your approach excels. Tables I and II are a good start in the right direction. Consider being more clear in the text about it.



Review #105C
===========================================================================

Overall merit
-------------
2. Weak reject

Reviewer confidence
-------------------
4. Certain

Paper summary
-------------
The paper proposes ImagePatriot, a distribution-based image immunization framework designed to protect images against unauthorized editing by diffusion models while preserving their perceptual quality. Unlike existing approaches that optimize perturbations against sampled latent representations or the diffusion denoising process, ImagePatriot directly manipulates the Gaussian distribution predicted by the model's variational autoencoder (VAE). Specifically, the authors introduce two optimization objectives: cross-entropy minimization H_min, which encourages the encoder to predict a distribution close to a fixed isotropic Gaussian with zero mean and predefined variance, thereby reducing the semantic information associated with the original image; and cross-entropy maximization H_max, which maximizes the cross-entropy between the latent distributions of the original and protected images to disrupt their semantic correspondence. Both objectives generate pixel-space adversarial perturbations using projected gradient descent or ascent under an L_\infty constraint. The framework additionally supports spatial masking to restrict perturbations to selected image regions, improving perceptual quality while potentially reducing protection effectiveness.

Novelty and interest
--------------------
1. Published before or openly known

Comments on novelty and interest
--------------------------------
The paper presents a new perspective on image immunization using two cross-entropy-based optimization objectives grounded in distribution. Using adversarial attacks on the VAE encoder has previously been discussed, and the objectives expand on existing encoder-based techniques. From a methodological perspective, the paper is interesting, but from a novelty perspective, it is incremental. The paper does not sufficiently describe the advantages of the distribution-level optimization over the existing methods.

Writing quality
---------------
2. Major but fixable issues in writing

Comments on writing quality
---------------------------
The paper is generally well organized, but frequent grammatical errors, awkward sentence structures, and inconsistent terminology affect its readability.

Experimental methodology
------------------------
2. Fixable mistakes in methodology

Comments on experimental methodology
------------------------------------
The evaluation lacks robustness testing and cross-model transferability analysis. Also, a subjective user study and controlled, quality-matched comparisons with baselines will further strengthen the experimentation.

Technical soundness
-------------------
2. Fixable technical errors

Comments on technical soundness
-------------------------------
The proposed optimization objective is technically valid, the relationship between these changes and downstream editing failure is not sufficiently established. The authors should perform additional ablation studies to isolate the effects of the latent mean and variance.

Do you think this submission raises ethical concerns?
-----------------------------------------------------
1. No

Ethical concerns (if any)
-------------------------
N/A

Additional comments for authors
-------------------------------
Strengths:
- By optimizing perturbations exclusively through the VAE encoder, the method avoids backpropagation through the full diffusion pipeline. This enables its application to both U-Net-based diffusion models and Diffusion Transformers without requiring architecture-specific denoising objectives.
- The two proposed objectives exhibit complementary behavior, with H_\min generally providing better perceptual quality and H_\max offering stronger editing disruption. This gives the framework flexibility in selecting protection characteristics.
- The integration of optional spatial masks into the optimization process allows perturbations to be restricted to selected image regions. This improves visual preservation and supports scenarios where only specific regions require protection.
- The authors examine changes in the encoder-predicted means and variances, alongside PCA projections, providing evidence that both objectives alter the distributions they are explicitly designed to manipulate.

Weakness:
- The method assumes that minimizing cross-entropy toward an isotropic Gaussian H_min or maximizing divergence from the original latent distribution H_max removes semantic information necessary for image editing. However, the paper does not establish a direct relationship between these distributional changes and the actual loss of semantic information.
- Both objectives manipulate the encoder-predicted mean and covariance simultaneously. The paper does not isolate these components through ablation studies, making it unclear whether protection primarily results from shifting latent means, modifying variances, or their combined effect.
- The method selects a zero-mean isotropic Gaussian with covariance \lambda I, but provides insufficient justification for this specific distribution and the selection of \lambda. Since the target variance directly influences the optimization objective, its effect on protection effectiveness and perceptual quality requires further investigation.
- Although the authors claim architectural generality, both objectives require gradient access to the target model's VAE encoder. The experiments optimize separate perturbations for each target encoder, leaving it unclear whether the resulting protection transfers across different models or encoder architectures.
- The evaluation primarily measures differences between edits of clean and immunized images. However, generating a different edited image does not necessarily indicate that the malicious editing objective has failed. The paper lacks a direct assessment connecting the proposed distributional objectives to unsuccessful execution of the requested edits.
- The proposed method relies on small pixel-space perturbations to manipulate the VAE encoder's latent distribution. However, the evaluation does not consider whether these perturbations remain effective after common preprocessing operations or adversarial removal techniques, such as diffusion-based purification, Gaussian denoising, and image compression. Without such experiments, it remains unclear whether the proposed distributional protection can withstand an adaptive adversary who preprocesses the immunized images before editing.
- Although the authors evaluate image quality using automated perceptual metrics, the proposed framework is intended to protect user-owned images, where visual acceptability is a critical consideration. A subjective user study comparing the original and immunized images across different protection methods would strengthen the evaluation by establishing whether the introduced perturbations are perceptually noticeable and acceptable to end users. This is particularly important given the paper's central claim of achieving a favorable trade-off between protection effectiveness and visual quality.



Review #105D
===========================================================================

Overall merit
-------------
2. Weak reject

Reviewer confidence
-------------------
3. Highly confident

Paper summary
-------------
This paper proposes ImagePatriot, a framework for protecting images against malicious diffusion-based editing using imperceptible perturbations. It introduces two cross-entropy-based objectives targeting the VAE encoder’s latent distributions and evaluates their effectiveness in balancing image quality and resistance to editing across different diffusion architectures.

Novelty and interest
--------------------
3. New contribution of moderate importance

Comments on novelty and interest
--------------------------------
The problem of ensuring that images are not edited (by GenAI models) once uploaded online is of great practical interest. The solution proposed by the authors is computationally efficient (operating only on the encoder) making it quite practical in many circumstances.

Writing quality
---------------
4. Well-written and clear paper

Comments on writing quality
---------------------------
The paper is well written and easy to follow. However, some of the decisions made are not justified (more comments below).

Experimental methodology
------------------------
2. Fixable mistakes in methodology

Comments on experimental methodology
------------------------------------
The methods are rigorously evaluated across various scenarios.

Technical soundness
-------------------
3. The paper is technically sound

Comments on technical soundness
-------------------------------
The proposed approach is evaluated on an objective and their evaluation seems to be faithful to the objective. Details on whether the objective itself is meaninful/not are highlighted below.

Do you think this submission raises ethical concerns?
-----------------------------------------------------
1. No

Additional comments for authors
-------------------------------
1. Evaluation is based on perceptual similarity metrics. However, perceptually dissimilar images may still satisfy adversarial goals (e.g., if request is to make the image of person carry a weapon, this can be achieved and making the photo black and white) -- this will cause high perceptual difference with the unmodified image (and same instruction) -- this satisfies the adversary's goal. This is not evaluated.

2. Are there prior works that target the encoder for similar (not the same) tasks? These are not discussed. The approach in itself (distribution matching/difference) is well known and not novel -- so novelty on this front needs to be characterized.

3. Defender needs to know the encoder to launch defenses; please correct me if this is false? How realistic is this? 

4. Why should pushing latent information towards the gaussian reduce information that can be learnt? This is not motivated well.

```