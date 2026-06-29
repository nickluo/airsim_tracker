import tensorrt as trt
import pycuda.driver as cuda
# import pycuda.autoinit  # Removed: manual context management for multi-threading
import numpy as np
import cv2

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

def corner2center(corner):
    """ convert (x1, y1, x2, y2) to (cx, cy, w, h)
    Args:
        conrner: Corner or np.array (4*N)
    Return:
        Center or np.array (4 * N)
    """
    x1, y1, x2, y2 = corner[0], corner[1], corner[2], corner[3]
    x = (x1 + x2) * 0.5
    y = (y1 + y2) * 0.5
    w = x2 - x1
    h = y2 - y1
    return x, y, w, h

class TrtEngine:
    def __init__(self, engine_path):
        self.logger = TRT_LOGGER
        with open(engine_path, 'rb') as f, trt.Runtime(self.logger) as runtime:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        
        self.context = self.engine.create_execution_context()
        self.stream = cuda.Stream()
        
        # Store tensor names and metadata
        self.input_names = []
        self.output_names = []
        self.tensor_allocations = {}  # name -> {'host': ..., 'device': ...}
        
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            dtype = trt.nptype(self.engine.get_tensor_dtype(name))
            
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.input_names.append(name)
                # For dynamic shapes, we'll allocate memory during inference
                self.tensor_allocations[name] = {'dtype': dtype, 'device': None, 'host': None}
            else:
                self.output_names.append(name)
                # For outputs, we also allocate dynamically
                self.tensor_allocations[name] = {'dtype': dtype, 'device': None, 'host': None}

    def __del__(self):
        # Free CUDA memory
        for name, allocation in self.tensor_allocations.items():
            if allocation['device'] is not None:
                allocation['device'].free()

    def __call__(self, inputs):
        """
        Execute inference with dynamic input shapes
        Args:
            inputs: List of numpy arrays, one for each input tensor
        """
        if len(inputs) != len(self.input_names):
            raise ValueError(f"Expected {len(self.input_names)} inputs, got {len(inputs)}")
        
        # Set input shapes and allocate/reallocate memory if needed
        for i, (name, inp) in enumerate(zip(self.input_names, inputs)):
            inp = np.ascontiguousarray(inp)
            
            # Set the input shape in the context
            self.context.set_input_shape(name, inp.shape)
            
            # Allocate or reallocate device memory if needed
            allocation = self.tensor_allocations[name]
            required_bytes = inp.nbytes
            
            if allocation['device'] is None or allocation['host'] is None or allocation['host'].nbytes != required_bytes:
                # Free old memory if it exists
                if allocation['device'] is not None:
                    allocation['device'].free()
                
                # Allocate new memory
                allocation['host'] = cuda.pagelocked_empty(inp.shape, allocation['dtype'])
                allocation['device'] = cuda.mem_alloc(required_bytes)
            
            # Copy input data to host buffer
            allocation['host'][:] = inp
            
            # Transfer to device
            cuda.memcpy_htod_async(allocation['device'], allocation['host'], self.stream)
            
            # Set tensor address
            self.context.set_tensor_address(name, int(allocation['device']))
        
        # Allocate output memory based on inferred shapes
        for name in self.output_names:
            output_shape = self.context.get_tensor_shape(name)
            allocation = self.tensor_allocations[name]
            
            # Calculate required size
            size = trt.volume(output_shape)
            required_bytes = size * np.dtype(allocation['dtype']).itemsize
            
            if allocation['device'] is None or allocation['host'] is None or allocation['host'].nbytes != required_bytes:
                # Free old memory if it exists
                if allocation['device'] is not None:
                    allocation['device'].free()
                
                # Allocate new memory
                allocation['host'] = cuda.pagelocked_empty(size, allocation['dtype'])
                allocation['device'] = cuda.mem_alloc(required_bytes)
            
            # Set tensor address
            self.context.set_tensor_address(name, int(allocation['device']))
        
        # Execute inference
        self.context.execute_async_v3(stream_handle=self.stream.handle)
        
        # Transfer outputs back to host
        outputs = []
        for name in self.output_names:
            allocation = self.tensor_allocations[name]
            output_shape = self.context.get_tensor_shape(name)
            
            cuda.memcpy_dtoh_async(allocation['host'], allocation['device'], self.stream)
            
            # Store output with shape info
            outputs.append((allocation['host'], output_shape))
        
        # Synchronize
        self.stream.synchronize()
        
        # Return outputs reshaped to correct dimensions
        return [out.reshape(shape) for out, shape in outputs]


class NanoTracker_trt():
    def __init__(self, model_backbone, model_head):
        self.score_size = 15
        self.min_wh = 5
        hanning = np.hanning(self.score_size)
        window = np.outer(hanning, hanning)
        self.window = window.flatten()
        self.stride = 16
        self.points = self.generate_points(self.stride, self.score_size)
        
        self.session_backbone = TrtEngine(model_backbone)
        self.session_head = TrtEngine(model_head)

        self.context_ratio = 0.5
        self.template_size = 127
        self.instance_size = 255
        self.window_influence = 0.455
        self.track_lr = 0.348
        self.track_penalty_k = 0.138
    
    @staticmethod
    def sz(w, h):
        pad = (w + h) * 0.5
        return np.sqrt((w + pad) * (h + pad))

    def generate_points(self, stride, size):
        ori = - (size // 2) * stride
        x, y = np.meshgrid([ori + stride * dx for dx in np.arange(0, size)],
                           [ori + stride * dy for dy in np.arange(0, size)])
        points = np.zeros((size * size, 2), dtype=np.float32)
        points[:, 0], points[:, 1] = x.astype(np.float32).flatten(), y.astype(np.float32).flatten()
        return points
    
    def get_subwindow(self, im, pos, model_sz, original_sz, avg_chans):
        if isinstance(pos, float):
            pos = [pos, pos]
        sz = original_sz
        im_sz = im.shape
        c = (original_sz + 1) / 2
        context_xmin = np.floor(pos[0] - c + 0.5)
        context_xmax = context_xmin + sz - 1
        context_ymin = np.floor(pos[1] - c + 0.5)
        context_ymax = context_ymin + sz - 1
        left_pad = int(max(0., -context_xmin))
        top_pad = int(max(0., -context_ymin))
        right_pad = int(max(0., context_xmax - im_sz[1] + 1))
        bottom_pad = int(max(0., context_ymax - im_sz[0] + 1))

        context_xmin = context_xmin + left_pad
        context_xmax = context_xmax + left_pad
        context_ymin = context_ymin + top_pad
        context_ymax = context_ymax + top_pad
        
        r, c, k = im.shape
        if any([top_pad, bottom_pad, left_pad, right_pad]):
            size = (r + top_pad + bottom_pad, c + left_pad + right_pad, k)
            te_im = np.zeros(size, np.uint8)
            te_im[top_pad:top_pad + r, left_pad:left_pad + c, :] = im
            if top_pad: te_im[0:top_pad, left_pad:left_pad + c, :] = avg_chans
            if bottom_pad: te_im[r + top_pad:, left_pad:left_pad + c, :] = avg_chans
            if left_pad: te_im[:, 0:left_pad, :] = avg_chans
            if right_pad: te_im[:, c + left_pad:, :] = avg_chans
            im_patch = te_im[int(context_ymin):int(context_ymax + 1),
                             int(context_xmin):int(context_xmax + 1), :]
        else:
            im_patch = im[int(context_ymin):int(context_ymax + 1),
                          int(context_xmin):int(context_xmax + 1), :]

        if not np.array_equal(model_sz, original_sz):
            im_patch = cv2.resize(im_patch, (model_sz, model_sz))
        im_patch = im_patch.transpose(2, 0, 1)
        im_patch = im_patch[np.newaxis, :, :, :]
        im_patch = im_patch.astype(np.float32)
        return im_patch

    def _convert_bbox(self, delta, point):
        delta = delta.reshape(4, -1)
        delta[0, :] = point[:, 0] - delta[0, :] #x1
        delta[1, :] = point[:, 1] - delta[1, :] #y1
        delta[2, :] = point[:, 0] + delta[2, :] #x2
        delta[3, :] = point[:, 1] + delta[3, :] #y2
        delta[0, :], delta[1, :], delta[2, :], delta[3, :] = corner2center(delta)
        return delta

    def _bbox_clip(self, cx, cy, width, height, boundary):
        cx = max(0, min(cx, boundary[1]))
        cy = max(0, min(cy, boundary[0]))
        width = max(self.min_wh, min(width, boundary[1]))
        height = max(self.min_wh, min(height, boundary[0]))
        return cx, cy, width, height

    def init(self, img, bbox):
        self.center_pos = np.array([bbox[0]+(bbox[2]-1)/2,
                                    bbox[1]+(bbox[3]-1)/2])
        self.size = np.array([bbox[2], bbox[3]])
        s_z = self.sz(*self.size)
        self.channel_average = np.mean(img, axis=(0, 1))
        z_crop = self.get_subwindow(img, self.center_pos,
                                    self.template_size,
                                    s_z, self.channel_average)
        self.z_f = self.session_backbone([z_crop])[0]

    def track(self, img):
        s_z = self.sz(*self.size)
        scale_z = self.template_size / s_z
        s_x = s_z * (self.instance_size / self.template_size)
        x_crop = self.get_subwindow(img, self.center_pos,
                                    self.instance_size,
                                    round(s_x), self.channel_average)
        
        x_f = self.session_backbone([x_crop])[0]
        
        # The head model might have a different output order
        outputs = self.session_head([self.z_f, x_f])
        
        # Find which output is cls and which is loc
        if outputs[0].shape == (1, 2, 15, 15):
             cls_logits, loc_reg = outputs[0], outputs[1]
        else:
             cls_logits, loc_reg = outputs[1], outputs[0]

        self.score = cls_logits
        logits = cls_logits.reshape(2, -1).T
        exp_score = np.exp(logits)
        score = exp_score[:, 1] / exp_score.sum(axis=1)
        pred_bbox = self._convert_bbox(loc_reg, self.points)
        
        def change(r):
            return np.maximum(r, 1. / r)

        s_c = change(self.sz(pred_bbox[2, :], pred_bbox[3, :]) /
                     (self.sz(self.size[0]*scale_z, self.size[1]*scale_z)))
        r_c = change((self.size[0]/self.size[1]) /
                     (pred_bbox[2, :]/pred_bbox[3, :]))
        penalty = np.exp(-(r_c * s_c - 1) * self.track_penalty_k)
        pscore = penalty * score 
        pscore = pscore * (1 - self.window_influence) + self.window * self.window_influence
        best_idx = np.argmax(pscore)
        bbox = pred_bbox[:, best_idx] / scale_z
        lr = penalty[best_idx] * score[best_idx] * self.track_lr
        cx = bbox[0] + self.center_pos[0]
        cy = bbox[1] + self.center_pos[1]  
        width = self.size[0] * (1 - lr) + bbox[2] * lr 
        height = self.size[1] * (1 - lr) + bbox[3] * lr 
        cx, cy, width, height = self._bbox_clip(cx, cy, width,
                                                height, img.shape[:2])
        self.center_pos = np.array([cx, cy])
        self.size = np.array([width, height])
        bbox = [cx - width / 2,
                cy - height / 2,
                width,
                height] 
        best_score = score[best_idx]
        return {
                'bbox': bbox,
                'best_score': best_score
               }
