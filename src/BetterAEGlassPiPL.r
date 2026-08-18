#include "AEConfig.h"
#include "AE_EffectVers.h"

#ifndef AE_OS_WIN
#include "AE_General.r"
#endif

resource 'PiPL' (16000) {
    {
        Kind { AEEffect },
        Name { "Better AE Glass" },
        Category { "Better AE" },
#ifdef AE_OS_WIN
    #if defined(AE_PROC_INTELx64)
        CodeWin64X86 { "EffectMain" },
    #elif defined(AE_PROC_ARM64)
        CodeWinARM64 { "EffectMain" },
    #endif
#elif defined(AE_OS_MAC)
        CodeMacIntel64 { "EffectMain" },
        CodeMacARM64 { "EffectMain" },
#endif
        AE_PiPL_Version { 2, 0 },
        AE_Effect_Spec_Version { PF_PLUG_IN_VERSION, PF_PLUG_IN_SUBVERS },
        /* PF_VERSION(1, 0, 0, PF_Stage_DEVELOP, 28) */
        AE_Effect_Version { 524316 },
        AE_Effect_Info_Flags { 0 },
        AE_Effect_Global_OutFlags {
            0x06000440
        },
        AE_Effect_Global_OutFlags_2 {
#ifdef BETTER_GLASS_ENABLE_GPU
            0x0A081488
#else
            0x08081488
#endif
        },
        AE_Effect_Match_Name { "com.betterae.glass" },
        AE_Reserved_Info { 0 }
    }
};
