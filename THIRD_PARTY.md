# Third-party code

Two files contain ports of code from other repositories, both under the MIT licence.

**`code/sr_base.py`**: the DCLS network is a port of `codes/config/DCLS/models/modules/dcls_arch.py` and
`codes/utils/dcls_utils.py` of https://github.com/megvii-research/DCLS-SR.
MIT License, Copyright (c) 2022 Megvii Inc.

**`code/sr_srtta.py`**: a port of `srtta.py`, `main_tta.py`, `data/patchkernel.py`, `model/edsr.py` and
`model/classifier.py` of https://github.com/DengZeshuai/SRTTA.
MIT License, Copyright (c) 2023 Zeshuai Deng

For both:

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

CDFormer (https://github.com/I2-Multimedia-Lab/CDFormer) is used through its own `model/` package, which is not
included here.
