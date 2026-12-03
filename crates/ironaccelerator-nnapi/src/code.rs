//! Integer codes NNAPI reads and writes (`int32_t`).
//!
//! `#[repr(transparent)]` newtypes, not Rust enums: the runtime may return a
//! value the bindings do not model (a newer feature level adds codes), and
//! materialising that as a Rust `enum` would be undefined behaviour. Same
//! contract as the CUDA and ROCm sys crates' `ffi_code!`, over `i32`.

/// Declare an `int32_t` code newtype with named associated constants.
macro_rules! nn_code {
    (
        $(#[$meta:meta])*
        pub struct $name:ident {
            $( $(#[$vmeta:meta])* $variant:ident = $value:expr, )*
        }
    ) => {
        $(#[$meta])*
        #[repr(transparent)]
        #[derive(Copy, Clone, PartialEq, Eq, Hash)]
        pub struct $name(pub i32);

        #[allow(non_upper_case_globals)]
        impl $name {
            $( $(#[$vmeta])* pub const $variant: Self = Self($value); )*

            /// Wrap a raw code. Every `i32` is a valid value.
            #[inline]
            pub const fn from_raw(raw: i32) -> Self {
                Self(raw)
            }

            /// The raw code.
            #[inline]
            pub const fn raw(self) -> i32 {
                self.0
            }

            /// Name of the constant this code matches, or `None` for a code
            /// the bindings do not model.
            pub fn name(self) -> Option<&'static str> {
                $( if self.0 == $value { return Some(stringify!($variant)); } )*
                None
            }
        }

        impl ::core::fmt::Debug for $name {
            fn fmt(&self, f: &mut ::core::fmt::Formatter<'_>) -> ::core::fmt::Result {
                match self.name() {
                    Some(n) => write!(f, "{}::{}", stringify!($name), n),
                    None => write!(f, "{}({})", stringify!($name), self.0),
                }
            }
        }
    };
}

pub(crate) use nn_code;
