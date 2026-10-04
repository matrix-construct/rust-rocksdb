//! Wide-column entities: reusable entity reads and borrowed column views.

use std::{
    fmt,
    marker::PhantomData,
    ptr::{NonNull, null},
};

use crate::{
    AsColumnFamilyRef, DBCommon, DBRawIteratorWithThreadMode, Error, ReadOptions, ThreadMode,
    db::{DBInner, DBWithThreadModeInner},
    ffi::{
        rocksdb_column_family_handle_t, rocksdb_create_coalescing_iterator, rocksdb_entity_t,
        rocksdb_get_entity_cf, rocksdb_multi_get_entity_cf, rocksdb_multi_get_entity_multi_cf,
        rocksdb_pinnablewidecolumns_create, rocksdb_pinnablewidecolumns_destroy,
        rocksdb_pinnablewidecolumns_status, rocksdb_pinnablewidecolumns_t, rocksdb_slice_t,
        rocksdb_widecolumn_t,
    },
    ffi_util::{borrowed_slice, convert_rocksdb_error, ffi_slice},
};

/// The columns of one entity, or `None` when its key is absent.
///
/// The columns borrow the results they were read from, so they last until the
/// next read into those results.
pub type Entity<'a> = Option<&'a [WideColumn<'a>]>;

/// One column of a wide-column entity: a binary name and value.
///
/// The empty name is the anonymous default column. The layout matches
/// `rocksdb_widecolumn_t`, so slices pass to and from RocksDB without copying.
/// A column cannot outlive the bytes it borrows:
///
/// ```compile_fail,E0505
/// use rust_rocksdb::WideColumn;
///
/// let bytes = vec![1];
/// let column = WideColumn::new(b"name", &bytes);
///
/// drop(bytes);
/// println!("{:?}", column.value());
/// ```
#[repr(C)]
#[derive(Clone, Copy)]
pub struct WideColumn<'a> {
    name: rocksdb_slice_t,
    value: rocksdb_slice_t,
    bytes: PhantomData<&'a [u8]>,
}

const _: () = {
    assert!(size_of::<WideColumn<'_>>() == size_of::<rocksdb_widecolumn_t>());
    assert!(align_of::<WideColumn<'_>>() == align_of::<rocksdb_widecolumn_t>());
};

/// Reusable results of entity reads, one per key in key order.
///
/// An entity read fills one of these, and the next read reuses its buffers. A DB
/// opened with a TTL holds no entities, and entity reads on it bypass the TTL,
/// so plain values keep their timestamp suffix. The results borrow the DB and
/// every column family handle they read, because pinned data can live in a
/// dropped family's own cache. The columns they hand out borrow the results
/// until the next read into them:
///
/// ```compile_fail,E0499
/// use rust_rocksdb::{DB, EntityResults, ReadOptions};
///
/// let db = DB::open_default("entities").unwrap();
/// let cf = db.cf_handle("default").unwrap();
/// let opts = ReadOptions::default();
/// let mut results = EntityResults::new();
/// let columns = db.get_entity_cf_opt(&cf, b"key", &opts, &mut results).unwrap();
///
/// db.get_entity_cf_opt(&cf, b"next", &opts, &mut results).unwrap();
/// println!("{:?}", columns);
/// ```
///
/// ```compile_fail,E0505
/// use rust_rocksdb::{DBWithThreadMode, EntityResults, MultiThreaded, ReadOptions};
///
/// let db = DBWithThreadMode::<MultiThreaded>::open_default("entities").unwrap();
/// let cf = db.cf_handle("default").unwrap();
/// let mut results = EntityResults::new();
///
/// db.get_entity_cf_opt(&cf, b"key", &ReadOptions::default(), &mut results).unwrap();
/// drop(cf);
/// println!("{}", results.len());
/// ```
pub struct EntityResults<'a> {
    inner: NonNull<rocksdb_pinnablewidecolumns_t>,
    keys: Vec<rocksdb_slice_t>,
    column_families: Vec<*mut rocksdb_column_family_handle_t>,
    entries: *const rocksdb_entity_t,
    len: usize,
    owner: PhantomData<&'a ()>,
}

/// Whether a batched read's keys are already in comparator order.
///
/// RocksDB sorts unsorted keys before reading them. Sorted keys skip that sort,
/// so they must truly be in order, or the read returns wrong results.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum KeyOrder {
    /// RocksDB sorts the keys itself.
    Unsorted = 0,
    /// The keys are already in order.
    Sorted = 1,
}

/// The `rocksdb_entity_t` codes that carry no error.
#[derive(Clone, Copy)]
enum Code {
    Found = 0,
    NotFound = 1,
}

impl<T: ThreadMode> DBCommon<T, DBWithThreadModeInner> {
    /// Reads one entity into reusable results.
    ///
    /// Returns `None` when the key is absent. The columns borrow `results` until
    /// its next read.
    pub fn get_entity_cf_opt<'a, 'r, K: AsRef<[u8]>>(
        &'a self,
        cf: &'a impl AsColumnFamilyRef,
        key: K,
        readopts: &ReadOptions,
        results: &'r mut EntityResults<'a>,
    ) -> Result<Entity<'r>, Error> {
        let key = key.as_ref();

        results.entries = unsafe {
            rocksdb_get_entity_cf(
                self.inner.inner(),
                readopts.inner,
                cf.inner(),
                key.as_ptr().cast(),
                key.len(),
                results.inner.as_ptr(),
            )
        };

        results.len = 1;
        results.entity(0, &results.entries()[0])
    }

    /// Reads the entity for each key, in input order.
    ///
    /// Each key's result is read back through [`EntityResults::get`] or
    /// [`EntityResults::iter`]. [`KeyOrder::Sorted`] means the keys are in the
    /// column family's comparator order.
    pub fn multi_get_entity_cf_opt<'a, 'k, K, I>(
        &'a self,
        cf: &'a impl AsColumnFamilyRef,
        keys: I,
        order: KeyOrder,
        readopts: &ReadOptions,
        results: &mut EntityResults<'a>,
    ) where
        K: AsRef<[u8]> + 'k + ?Sized,
        I: IntoIterator<Item = &'k K>,
    {
        results.keys.clear();
        results
            .keys
            .extend(keys.into_iter().map(|key| ffi_slice(key.as_ref())));

        results.entries = unsafe {
            rocksdb_multi_get_entity_cf(
                self.inner.inner(),
                readopts.inner,
                cf.inner(),
                results.keys.len(),
                results.keys.as_ptr(),
                u8::from(order),
                results.inner.as_ptr(),
            )
        };

        results.len = results.keys.len();
    }

    /// Reads the entity for each `(column family, key)` pair, in input order.
    ///
    /// An attribute-group read (one key across several column families) is this
    /// call with one pair per group; RocksDB's grouped reads run the same batched
    /// lookup over those pairs. [`KeyOrder::Sorted`] means the pairs are ordered
    /// by [`AsColumnFamilyRef::id`] and then by key in comparator order.
    pub fn multi_get_entity_multi_cf_opt<'a, 'k, C, K, I>(
        &'a self,
        keys: I,
        order: KeyOrder,
        readopts: &ReadOptions,
        results: &mut EntityResults<'a>,
    ) where
        C: AsColumnFamilyRef + 'a,
        K: AsRef<[u8]> + 'k + ?Sized,
        I: IntoIterator<Item = (&'a C, &'k K)>,
    {
        results.keys.clear();
        results.column_families.clear();
        for (cf, key) in keys {
            results.keys.push(ffi_slice(key.as_ref()));
            results.column_families.push(cf.inner());
        }

        results.entries = unsafe {
            rocksdb_multi_get_entity_multi_cf(
                self.inner.inner(),
                readopts.inner,
                results.keys.len(),
                results.column_families.as_ptr(),
                results.keys.as_ptr(),
                u8::from(order),
                results.inner.as_ptr(),
            )
        };

        results.len = results.keys.len();
    }

    /// Opens one iterator over several column families.
    ///
    /// Each key's columns are merged across the families, later families
    /// shadowing earlier ones per column name, and read through
    /// [`DBRawIteratorWithThreadMode::columns`]. The iterator starts unpositioned
    /// and owns `readopts`. On a DB opened with a TTL, plain values keep their
    /// timestamp suffix.
    pub fn coalescing_iterator_opt<'a: 'b, 'b, C, I>(
        &'a self,
        cfs: I,
        readopts: ReadOptions,
    ) -> DBRawIteratorWithThreadMode<'b, Self>
    where
        C: AsColumnFamilyRef + 'b,
        I: IntoIterator<Item = &'b C>,
    {
        let cfs: Vec<_> = cfs.into_iter().map(C::inner).collect();
        let inner = unsafe {
            rocksdb_create_coalescing_iterator(
                self.inner.inner(),
                readopts.inner,
                cfs.as_ptr(),
                cfs.len(),
            )
        };

        DBRawIteratorWithThreadMode::from_inner(inner, readopts)
    }
}

impl From<KeyOrder> for u8 {
    #[inline]
    fn from(order: KeyOrder) -> Self {
        match order {
            KeyOrder::Unsorted => 0,
            KeyOrder::Sorted => 1,
        }
    }
}

impl<'a> WideColumn<'a> {
    /// A column borrowing `name` and `value`.
    ///
    /// Nothing is copied; the column lives no longer than either borrow.
    pub const fn new(name: &'a [u8], value: &'a [u8]) -> Self {
        Self {
            name: ffi_slice(name),
            value: ffi_slice(value),
            bytes: PhantomData,
        }
    }

    /// The column's name.
    ///
    /// The anonymous default column's name is empty.
    #[inline]
    pub fn name(&self) -> &'a [u8] {
        unsafe { borrowed_slice(self.name.data.cast(), self.name.size) }
    }

    /// The column's value.
    ///
    /// A value written with a plain `put` reads back as the anonymous default
    /// column's value.
    #[inline]
    pub fn value(&self) -> &'a [u8] {
        unsafe { borrowed_slice(self.value.data.cast(), self.value.size) }
    }
}

impl PartialEq for WideColumn<'_> {
    fn eq(&self, other: &Self) -> bool {
        (self.name(), self.value()) == (other.name(), other.value())
    }
}

impl Eq for WideColumn<'_> {}

impl fmt::Debug for WideColumn<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        (self.name(), self.value()).fmt(f)
    }
}

// SAFETY: A column is two immutable borrowed byte slices.
unsafe impl Send for WideColumn<'_> {}
unsafe impl Sync for WideColumn<'_> {}

impl EntityResults<'_> {
    /// Empty results, ready for a first read.
    ///
    /// The engine-side holder is allocated here; its buffers grow on first use.
    pub fn new() -> Self {
        Self {
            inner: NonNull::new(unsafe { rocksdb_pinnablewidecolumns_create() }).unwrap(),
            keys: Vec::new(),
            column_families: Vec::new(),
            entries: null(),
            len: 0,
            owner: PhantomData,
        }
    }

    /// The number of results from the last read.
    ///
    /// It equals the number of keys that read was given, and is zero before any
    /// read.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the last read had no keys.
    ///
    /// Fresh results, before any read, are empty too.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The result for the key at `index` in the last read.
    ///
    /// The outer `None` means `index` is out of range. Within it, an error is
    /// that key's own read failure, and an `Ok` holds the key's [`Entity`].
    pub fn get(&self, index: usize) -> Option<Result<Entity<'_>, Error>> {
        self.entries()
            .get(index)
            .map(|entry| self.entity(index, entry))
    }

    /// Every result from the last read, in key order.
    ///
    /// Each item is what [`get`](Self::get) returns for its index: a per-key
    /// error, or that key's [`Entity`].
    pub fn iter(&self) -> impl ExactSizeIterator<Item = Result<Entity<'_>, Error>> + '_ {
        self.entries()
            .iter()
            .enumerate()
            .map(|(index, entry)| self.entity(index, entry))
    }

    #[inline]
    fn entries(&self) -> &[rocksdb_entity_t] {
        unsafe { borrowed_slice(self.entries, self.len) }
    }

    fn entity(&self, index: usize, entry: &rocksdb_entity_t) -> Result<Entity<'_>, Error> {
        match Code::try_from(entry.code) {
            Ok(Code::NotFound) => Ok(None),
            Ok(Code::Found) => Ok(Some(unsafe {
                borrowed_slice(entry.columns.cast(), entry.num_columns)
            })),
            Err(_) => Err(convert_rocksdb_error(unsafe {
                rocksdb_pinnablewidecolumns_status(self.inner.as_ptr(), index)
            })),
        }
    }
}

impl TryFrom<u8> for Code {
    type Error = u8;

    fn try_from(code: u8) -> Result<Self, Self::Error> {
        match code {
            0 => Ok(Self::Found),
            1 => Ok(Self::NotFound),
            error => Err(error),
        }
    }
}

impl Default for EntityResults<'_> {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for EntityResults<'_> {
    fn drop(&mut self) {
        unsafe { rocksdb_pinnablewidecolumns_destroy(self.inner.as_ptr()) }
    }
}

// SAFETY: Pinned results are immutable through shared borrows; reads require
// exclusive access. Scratch pointers are only dereferenced during a read.
unsafe impl Send for EntityResults<'_> {}
unsafe impl Sync for EntityResults<'_> {}
