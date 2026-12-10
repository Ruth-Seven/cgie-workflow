# Oystercatcher example (Chapter 3)

The thesis illustrates CGIE with a target oystercatcher and a sibling-class little blue heron. These are the textual prompts from the thesis; source images are omitted because they are ImageNet data.

**Target image description**

> A photo of a oystercatcher (bird) standing on a rocky shore, with a black-and-white plumage and a bright orange beak, in a sunlit coastal scene.

**Sibling reference description**

> A photo of a little blue heron (bird) standing in shallow water, with gray-blue plumage and a long neck, in a pond dotted with lily pads and surrounded by green foliage.

**Extended target description**

> A photo of a oystercatcher (bird) wading through shallow tidal water, with a glossy black head and back, white underparts, and a long, thick orange-red bill, in a muddy estuary with scattered seashells and a distant sandbar.

The image editor receives the target image first, sibling image second, and an instruction that preserves the oystercatcher while transferring only compatible setting/composition context. The heron's anatomy and appearance must not be copied. The resulting image is accepted only if its CLIP score against the class-center text passes the configured threshold.
