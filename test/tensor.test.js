import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { Tensor } from '../src/index.js';

const approx = (a, b) => Math.abs(a - b) < 0.001;

describe('Creation', () => {
  it('should create from array', () => {
    const t = new Tensor([[1, 2], [3, 4]]);
    assert.deepEqual(t.shape, [2, 2]);
    assert.equal(t.rank, 2);
    assert.equal(t.size, 4);
  });
  it('should create zeros', () => {
    const t = Tensor.zeros([3, 3]);
    assert.equal(t.get([0, 0]), 0);
  });
  it('should create ones', () => assert.equal(Tensor.ones([2, 2]).get([1, 1]), 1));
  it('should create arange', () => {
    const t = Tensor.arange(0, 5);
    assert.deepEqual([...t.data], [0, 1, 2, 3, 4]);
  });
});

describe('Access', () => {
  it('should get/set', () => {
    const t = new Tensor([[1, 2], [3, 4]]);
    assert.equal(t.get([0, 1]), 2);
    assert.equal(t.get([1, 0]), 3);
  });
});

describe('Reshape', () => {
  it('should reshape', () => {
    const t = Tensor.arange(0, 6).reshape([2, 3]);
    assert.deepEqual(t.shape, [2, 3]);
    assert.equal(t.get([1, 2]), 5);
  });
  it('should reject invalid reshape', () => {
    assert.throws(() => Tensor.arange(0, 6).reshape([2, 4]));
  });
});

describe('Transpose', () => {
  it('should transpose 2D', () => {
    const t = new Tensor([[1, 2, 3], [4, 5, 6]]);
    const tr = t.transpose();
    assert.deepEqual(tr.shape, [3, 2]);
    assert.equal(tr.get([0, 1]), 4);
  });
});

describe('Arithmetic', () => {
  it('should add tensors', () => {
    const a = new Tensor([1, 2, 3], [3]);
    const b = new Tensor([4, 5, 6], [3]);
    assert.deepEqual([...a.add(b).data], [5, 7, 9]);
  });
  it('should add scalar', () => {
    assert.deepEqual([...new Tensor([1, 2, 3], [3]).add(10).data], [11, 12, 13]);
  });
  it('should multiply', () => {
    assert.deepEqual([...new Tensor([2, 3], [2]).mul(new Tensor([4, 5], [2])).data], [8, 15]);
  });
});

describe('Matmul', () => {
  it('should multiply matrices', () => {
    const a = new Tensor([[1, 2], [3, 4]]);
    const b = new Tensor([[5, 6], [7, 8]]);
    const c = a.matmul(b);
    assert.equal(c.get([0, 0]), 19);
    assert.equal(c.get([1, 1]), 50);
  });
});

describe('Reductions', () => {
  it('should sum', () => assert.equal(new Tensor([1, 2, 3, 4], [4]).sum(), 10));
  it('should mean', () => assert.equal(new Tensor([2, 4, 6], [3]).mean(), 4));
  it('should max/min', () => {
    const t = new Tensor([3, 1, 4, 1, 5], [5]);
    assert.equal(t.max(), 5);
    assert.equal(t.min(), 1);
  });
});

describe('Map', () => {
  it('should apply function', () => {
    const t = new Tensor([1, 4, 9], [3]).map(Math.sqrt);
    assert.ok(approx(t.data[0], 1));
    assert.ok(approx(t.data[1], 2));
    assert.ok(approx(t.data[2], 3));
  });
});

describe('toArray', () => {
  it('should convert back to nested array', () => {
    const t = new Tensor([[1, 2], [3, 4]]);
    assert.deepEqual(t.toArray(), [[1, 2], [3, 4]]);
  });
});
