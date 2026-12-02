Changes to the API
^^^^^^^^^^^^^^^^^^

.. Note to developers!
   Please use """"""" to underline the individual entries for fixed issues in the subfolders,
   otherwise the formatting on the webpage is messed up.
   Also, please use the syntax :issue:`number` to reference issues on GitLab, without
   a space between the colon and number!

Direct storage of ``TimeControl`` affects functions in ``pargs.h`` and ``trxio.h``
""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

During command line argument parsing, time control flags (``-b``, ``-e`` and ``-dt``)
are set to an input ``gmx::TimeControl`` struct (in ``gromacs/fileio/timecontrol.h``)
instead of to global variables. The following functions are affected:

``parse_common_args`` takes an extra ``gmx::TimeControl*`` input, which can be ``nullptr``.
If time control is desired a non-``nullptr`` object must be passed.

``read_first_frame`` and ``read_first_x`` both take an extra ``gmx::TimeControl*`` input,
which can be ``nullptr`` if time control is not desired.

``check_times`` takes an extra ``gmx::TimeControl&`` input containing the time control
parameters to check against.

The installed header ``gromacs/libgromacs_export.h`` is removed
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

The generated header and its ``LIBGROMACS_EXPORT`` macro were only needed
so that code linking to a Windows DLL of ``libgromacs`` could use data
symbols of the library. The data that is used from outside the library
is now defined in the installed headers that declare it: the
``interaction_function`` table in ``gromacs/topology/ifunc.h`` is
``inline constexpr``, and ``c_pbcTypeNames`` in ``gromacs/pbcutil/pbc.h``
is ``inline const``. Code that included ``gromacs/libgromacs_export.h``
or used ``LIBGROMACS_EXPORT`` should no longer do so.

:issue:`3288`

The ``Gromacs::legacy_api`` CMake target is removed
"""""""""""""""""""""""""""""""""""""""""""""""""""

The installed CMake package no longer provides the imported target
``Gromacs::legacy_api``. The legacy API headers are still installed when
|Gromacs| is configured with ``GMX_INSTALL_LEGACY_API=ON``, and are
available to code that links the imported target ``Gromacs::libgromacs``,
which is unchanged. Code that linked ``Gromacs::legacy_api`` should link
``Gromacs::libgromacs`` instead.

:issue:`5718`
:issue:`3288`

``gromacs/options/timeunitmanager.h`` no longer includes ``gromacs/fileio/oenv.h``
""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

The header now only declares ``gmx::TimeUnit``. Code that uses the
values of ``gmx::TimeUnit`` or other declarations of
``gromacs/fileio/oenv.h`` should include that header directly.

:issue:`3288`
