#nullable enable
using System;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using Microsoft.Win32.SafeHandles;

namespace CraftZero
{
    [StructLayout(LayoutKind.Sequential)]
    public struct CzRecipe
    {
        public uint RecipeId;
        public int RecipeLevel;
        public uint ConditionsFlag;
        public int MaxProgress;
        public int MaxQuality;
        public int MaxDurability;
        public int ProgressDivider;
        public int ProgressModifier;
        public int QualityDivider;
        public int QualityModifier;
        public byte JobLevel;
        public byte IsExpert;
        public byte IsCosmic;
        public byte StellarSteadyHandCharges;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct CzStats
    {
        public int Craftsmanship;
        public int Control;
        public int MaxCp;
        public byte Level;
        public byte Manipulation;
        public byte SplendorousBuff;
        public byte Specialist;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct CzState
    {
        public int Step;
        public int Progress;
        public int Quality;
        public int Durability;
        public int Cp;
        public uint MaterialMiracleRemainingUs;
        public byte Condition;
        public byte InnerQuiet;
        public byte MuscleMemory;
        public byte WasteNot;
        public byte Veneration;
        public byte Innovation;
        public byte GreatStrides;
        public byte Manipulation;
        public byte FinalAppraisal;
        public byte StellarSteadyHand;
        public byte TrainedPerfectionActive;
        public byte TrainedPerfectionUsed;
        public byte HeartAndSoulActive;
        public byte HeartAndSoulUsed;
        public byte QuickInnovationUsed;
        public byte CarefulObsUsed;
        public byte StellarSteadyHandCharges;
        public byte ExpedienceActive;
        public byte Combo;
        public byte MaterialMiracleAvailable;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct CzRequest
    {
        public ulong CraftId;
        public CzRecipe Recipe;
        public CzStats Stats;
        public CzState State;
        public int StartingQuality;
        public int TargetQuality;
        public uint Sims;
        public int ObservedAction;
        public uint Source;
        public static CzRequest Create() => new CzRequest { ObservedAction = -1, TargetQuality = -1 };
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct CzAdvice
    {
        public double ElapsedMs;
        public int Action;
        public uint SimsExecuted;
        public byte Terminal;
        public byte CanFinish;
        public byte CacheHit;
        public byte Reserved0, Reserved1, Reserved2, Reserved3, Reserved4;
    }

    /// Reuse one instance across steps. Invoke on a worker thread, in craft order.
    public sealed class Inference : SafeHandleZeroOrMinusOneIsInvalid
    {
        private const string Library = "craftzero_inference";
        private const CallingConvention Cdecl = CallingConvention.Cdecl;

        [DllImport("kernel32.dll", ExactSpelling = true, CharSet = CharSet.Unicode, SetLastError = true)]
        private static extern IntPtr LoadLibraryExW(string file, IntPtr reserved, uint flags);

        [DllImport(Library, CallingConvention = Cdecl)]
        private static extern uint cz_abi_version();
        [DllImport(Library, CallingConvention = Cdecl)]
        private static extern IntPtr cz_create(byte[] model, byte[]? catalog, byte[]? cache, uint threads, out IntPtr instance);
        [DllImport(Library, CallingConvention = Cdecl)]
        private static extern IntPtr cz_create_json(byte[] options, out IntPtr instance);
        [DllImport(Library, CallingConvention = Cdecl)]
        private static extern IntPtr cz_info_json(Inference instance, out IntPtr result);
        [DllImport(Library, CallingConvention = Cdecl)]
        private static extern IntPtr cz_advise(Inference instance, ref CzRequest request, out CzAdvice advice);
        [DllImport(Library, CallingConvention = Cdecl)]
        private static extern IntPtr cz_advise_json(Inference instance, byte[] request, out IntPtr result);
        [DllImport(Library, CallingConvention = Cdecl)]
        private static extern IntPtr cz_lookup_json(Inference instance, byte[] query, out IntPtr result);
        [DllImport(Library, CallingConvention = Cdecl)]
        private static extern IntPtr cz_reset(Inference instance);
        [DllImport(Library, CallingConvention = Cdecl)]
        private static extern IntPtr cz_trace(Inference instance, byte[]? dir, uint keep, byte[]? client);
        [DllImport(Library, CallingConvention = Cdecl)]
        private static extern void cz_destroy(IntPtr instance);
        [DllImport(Library, CallingConvention = Cdecl)]
        private static extern void cz_string_free(IntPtr text);

        private static readonly object LoadLock = new object();
        private static IntPtr module;

        public const uint AbiVersion = 3;

        /// Directory containing craftzero_inference.dll. Defaults to the assembly folder.
        public static string? LibraryDirectory { get; set; }

        public Inference(string model, string? catalog = null, string? cache = null, uint threads = 1)
            : base(true)
        {
            LoadNative();
            Check(cz_create(Utf8(model), catalog == null ? null : Utf8(catalog),
                cache == null ? null : Utf8(cache), threads, out var instance));
            SetHandle(instance);
        }

        private Inference(IntPtr instance)
            : base(true)
        {
            SetHandle(instance);
        }

        /// Create from a cz_create_json options object, e.g. {"model":"...","table_free":true}.
        public static Inference FromOptionsJson(string options)
        {
            LoadNative();
            Check(cz_create_json(Utf8(options), out var instance));
            return new Inference(instance);
        }

        private static void LoadNative()
        {
            if (!Environment.Is64BitProcess)
                throw new PlatformNotSupportedException("CraftZero requires x64.");
            if (Environment.OSVersion.Platform == PlatformID.Win32NT)
            {
                lock (LoadLock)
                {
                    // Resolve the DLL next to the plugin assembly. Keep the native
                    // module loaded for the lifetime of the process, including solver workers.
                    if (module == IntPtr.Zero)
                    {
                        // ACT loads plugins from a byte array, so Assembly.Location can be empty.
                        var dir = LibraryDirectory;
                        if (string.IsNullOrEmpty(dir))
                        {
                            var location = typeof(Inference).Assembly.Location;
                            if (!string.IsNullOrEmpty(location)) dir = Path.GetDirectoryName(location);
                        }
                        if (string.IsNullOrEmpty(dir)) dir = AppDomain.CurrentDomain.BaseDirectory;
                        module = LoadLibraryExW(Path.Combine(dir!, Library + ".dll"), IntPtr.Zero, 0x1100);
                        if (module == IntPtr.Zero)
                            throw new System.ComponentModel.Win32Exception(Marshal.GetLastWin32Error());
                    }
                }
            }
            if (cz_abi_version() != AbiVersion)
                throw new InvalidOperationException("Incompatible CraftZero ABI.");
        }

        /// Model metadata, resolved options and status ("ok" or "recovering").
        public string InfoJson()
        {
            Check(cz_info_json(this, out var result));
            return Take(result);
        }

        public CzAdvice Advise(CzRequest request)
        {
            Check(cz_advise(this, ref request, out var advice));
            return advice;
        }

        public string AdviseJson(string request)
        {
            Check(cz_advise_json(this, Utf8(request), out var result));
            return Take(result);
        }

        public string LookupJson(string query)
        {
            Check(cz_lookup_json(this, Utf8(query), out var result));
            return Take(result);
        }

        /// Forget all crafts and reseed the RNG. Answers then match a new instance; the model stays loaded.
        public void Reset() => Check(cz_reset(this));

        /// Trace every later AdviseJson call to one JSON Lines file per craft in directory, keeping the
        /// newest keep files (0 = 50). Each new craft resets the instance first. Null stops tracing.
        public void Trace(string? directory, uint keep = 0, string? client = null) =>
            Check(cz_trace(this, directory == null ? null : Utf8(directory), keep, client == null ? null : Utf8(client)));

        protected override bool ReleaseHandle()
        {
            cz_destroy(handle);
            return true;
        }

        private static byte[] Utf8(string text)
        {
            if (text.IndexOf('\0') >= 0) throw new ArgumentException("Embedded NUL.");
            return Encoding.UTF8.GetBytes(text + "\0");
        }

        private static void Check(IntPtr error)
        {
            if (error != IntPtr.Zero) throw new InvalidOperationException(Take(error));
        }

        private static string Take(IntPtr text)
        {
            try
            {
                int count = 0;
                while (Marshal.ReadByte(text, count) != 0) count++;
                var bytes = new byte[count];
                Marshal.Copy(text, bytes, 0, count);
                return Encoding.UTF8.GetString(bytes);
            }
            finally { cz_string_free(text); }
        }
    }
}
