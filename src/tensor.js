// tensor.js — N-dimensional tensor operations

export class Tensor {
  constructor(data, shape) {
    if (Array.isArray(data)) {
      this.data = new Float64Array(data.flat(Infinity));
      this.shape = shape || inferShape(data);
    } else {
      this.data = data instanceof Float64Array ? data : new Float64Array(data);
      this.shape = shape;
    }
    this.strides = computeStrides(this.shape);
    this.size = this.data.length;
  }

  get rank() { return this.shape.length; }
  get(indices) { return this.data[this._offset(indices)]; }
  set(indices, value) { this.data[this._offset(indices)] = value; return this; }

  _offset(indices) {
    let offset = 0;
    for (let i = 0; i < indices.length; i++) offset += indices[i] * this.strides[i];
    return offset;
  }

  reshape(newShape) {
    const size = newShape.reduce((a, b) => a * b, 1);
    if (size !== this.size) throw new Error('Reshape size mismatch');
    return new Tensor(new Float64Array(this.data), newShape);
  }

  transpose() {
    if (this.rank !== 2) throw new Error('Transpose requires 2D tensor');
    const [rows, cols] = this.shape;
    const result = new Float64Array(this.size);
    for (let i = 0; i < rows; i++)
      for (let j = 0; j < cols; j++)
        result[j * rows + i] = this.data[i * cols + j];
    return new Tensor(result, [cols, rows]);
  }

  // Element-wise operations
  add(other) { return this._elementWise(other, (a, b) => a + b); }
  sub(other) { return this._elementWise(other, (a, b) => a - b); }
  mul(other) { return this._elementWise(other, (a, b) => a * b); }
  div(other) { return this._elementWise(other, (a, b) => a / b); }

  _elementWise(other, fn) {
    if (typeof other === 'number') {
      const result = new Float64Array(this.size);
      for (let i = 0; i < this.size; i++) result[i] = fn(this.data[i], other);
      return new Tensor(result, [...this.shape]);
    }
    const result = new Float64Array(this.size);
    for (let i = 0; i < this.size; i++) result[i] = fn(this.data[i], other.data[i]);
    return new Tensor(result, [...this.shape]);
  }

  // Matrix multiplication
  matmul(other) {
    if (this.rank !== 2 || other.rank !== 2) throw new Error('matmul requires 2D tensors');
    const [m, k1] = this.shape;
    const [k2, n] = other.shape;
    if (k1 !== k2) throw new Error('Inner dimensions must match');
    const result = new Float64Array(m * n);
    for (let i = 0; i < m; i++)
      for (let j = 0; j < n; j++) {
        let sum = 0;
        for (let k = 0; k < k1; k++) sum += this.data[i * k1 + k] * other.data[k * n + j];
        result[i * n + j] = sum;
      }
    return new Tensor(result, [m, n]);
  }

  // Reductions
  sum(axis) {
    if (axis === undefined) return this.data.reduce((a, b) => a + b, 0);
    // Sum along axis
    const newShape = [...this.shape]; newShape.splice(axis, 1);
    const result = new Float64Array(newShape.reduce((a, b) => a * b, 1));
    // Simplified: flatten sum
    for (let i = 0; i < this.size; i++) {
      const idx = Math.floor(i / this.strides[axis]) * (newShape[0] || 1) + (i % (this.strides[axis] || 1));
      result[idx % result.length] += this.data[i];
    }
    return new Tensor(result, newShape.length ? newShape : [1]);
  }

  mean() { return this.sum() / this.size; }
  max() { return Math.max(...this.data); }
  min() { return Math.min(...this.data); }

  // Apply function element-wise
  map(fn) {
    const result = new Float64Array(this.size);
    for (let i = 0; i < this.size; i++) result[i] = fn(this.data[i], i);
    return new Tensor(result, [...this.shape]);
  }

  clone() { return new Tensor(new Float64Array(this.data), [...this.shape]); }
  toArray() { return unflatten(this.data, this.shape); }
  toString() { return `Tensor(shape=[${this.shape}], data=[${[...this.data].slice(0, 10).join(', ')}${this.size > 10 ? '...' : ''}])`; }

  static zeros(shape) { return new Tensor(new Float64Array(shape.reduce((a, b) => a * b, 1)), shape); }
  static ones(shape) { const t = Tensor.zeros(shape); t.data.fill(1); return t; }
  static rand(shape) { const size = shape.reduce((a, b) => a * b, 1); return new Tensor(Float64Array.from({ length: size }, () => Math.random()), shape); }
  static arange(start, end, step = 1) { const data = []; for (let i = start; i < end; i += step) data.push(i); return new Tensor(data, [data.length]); }
}

function inferShape(arr) {
  const shape = [];
  let current = arr;
  while (Array.isArray(current)) { shape.push(current.length); current = current[0]; }
  return shape;
}

function computeStrides(shape) {
  const strides = new Array(shape.length);
  strides[shape.length - 1] = 1;
  for (let i = shape.length - 2; i >= 0; i--) strides[i] = strides[i + 1] * shape[i + 1];
  return strides;
}

function unflatten(data, shape) {
  if (shape.length === 1) return [...data];
  const result = [];
  const chunkSize = data.length / shape[0];
  for (let i = 0; i < shape[0]; i++) {
    result.push(unflatten(data.slice(i * chunkSize, (i + 1) * chunkSize), shape.slice(1)));
  }
  return result;
}
