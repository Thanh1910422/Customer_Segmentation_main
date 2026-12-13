# Ban cap nhat giam chieu tu dong - Customer Segmentation

## Thay doi chinh
1. Khong con danh sach `SUGGESTED_FEATURES` khai bao thu cong.
2. Tu dong lay tat ca cot so, khong su dung `CUST_ID` dang chuoi lam feature.
3. `VarianceThreshold(threshold=0.0)` loai cot co phuong sai bang 0.
4. Log1p duoc ap dung theo dieu kien du lieu: cot khong am va skewness > 1.
5. Horn Parallel Analysis (500 lan mo phong, nguong phan vi 95%) tu dong chon so PC.
6. Tham so tien xu ly va PCA chi duoc fit tren TRAIN; TEST chi transform.

## Cach ap dung
Giai nen patch vao thu muc goc `Customer_Segmentation-main`.
Sao chep de ghi de:
- `src/preprocessing.py`
- `src/prepare_data.py`

Sau do chay tu thu muc goc du an:
```bash
python src/prepare_data.py
python src/k_mean/select_k.py
python src/k_mean/train.py
python src/k_mean/test.py
python src/gmm/select_config.py
python src/gmm/train.py
python src/gmm/test.py
python src/compare_models.py
```

Neu muon chay lai toan bo ket qua, can chay lai tu `prepare_data.py` de tao lai cac file `*_pca.csv`, sau do chay lai cac buoc phan cum. Khong dung cac model `.joblib` cu voi du lieu PCA moi.

## Minh chung duoc tao sau khi chay
Trong `results/preprocessing/`:
- `03_feature_selection_audit.csv`: tung bien duoc giu/loai va ly do.
- `04_parallel_analysis.csv`: eigenvalue du lieu that va nguong ngau nhien.
- `05_pca_explained_variance.csv`: phuong sai giai thich tung PC.
- `06_pca_loadings.csv`: he so dong gop cua bien goc vao tung PC.
- `07_feature_correlation_matrix.csv`: ma tran tuong quan.
- `09_dimension_reduction_summary.csv`: so chieu truoc/sau.

## Luu y phuong phap
Parallel Analysis khong nham dat muc tieu 95% phuong sai. No giu cac thanh phan co eigenvalue lon hon nguong nhieu ngau nhien. Vi vay tong phuong sai giu lai co the thap hon 95%; day la ket qua cua tieu chi thong ke, khong phai loi.
