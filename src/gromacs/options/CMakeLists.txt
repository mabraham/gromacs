#
# This file is part of the GROMACS molecular simulation package.
#
# Copyright 2010- The GROMACS Authors
# and the project initiators Erik Lindahl, Berk Hess and David van der Spoel.
# Consult the AUTHORS/COPYING files and https://www.gromacs.org for details.
#
# GROMACS is free software; you can redistribute it and/or
# modify it under the terms of the GNU Lesser General Public License
# as published by the Free Software Foundation; either version 2.1
# of the License, or (at your option) any later version.
#
# GROMACS is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
# Lesser General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public
# License along with GROMACS; if not, see
# https://www.gnu.org/licenses, or write to the Free Software Foundation,
# Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301  USA.
#
# If you want to redistribute modifications to GROMACS, please
# consider that scientific software is very special. Version
# control is crucial - bugs must be traceable. We will be happy to
# consider code for inclusion in the official distribution, but
# derived work must not be called official GROMACS. Details are found
# in the README & COPYING files - if they are missing, get the
# official version at https://www.gromacs.org.
#
# To help us fund GROMACS development, we humbly ask that you cite
# the research papers on the package. Check out https://www.gromacs.org.

# Set up the module library. Its sources are compiled as part of libgromacs,
# so the target only carries the interface (headers and dependencies); this
# keeps test and tool targets that link options from embedding duplicate
# objects (which triggers ASan ODR violations).
add_library(options INTERFACE)

set(OPTIONS_SOURCES
        ${CMAKE_CURRENT_SOURCE_DIR}/abstractoption.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/abstractsection.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/basicoptions.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/behaviorcollection.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/filenameoption.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/filenameoptionmanager.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/options.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/optionsassigner.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/optionsection.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/optionsvisitor.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/timeunitmanager.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/treesupport.cpp
        )
set(LIBGROMACS_SOURCES ${LIBGROMACS_SOURCES} ${OPTIONS_SOURCES} PARENT_SCOPE)

# Public interface for modules, including dependencies and interfaces
target_include_directories(options INTERFACE
                           $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)

# Module dependencies of the installed headers.
target_link_libraries(options INTERFACE
                      fileio
                      utility)

target_sources(options
    INTERFACE
        FILE_SET public_headers
        TYPE HEADERS
        BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/include
        FILES
            include/gromacs/options/abstractoption.h
            include/gromacs/options/basicoptions.h
            include/gromacs/options/filenameoption.h
            include/gromacs/options/filenameoptionmanager.h
            include/gromacs/options/ioptionsbehavior.h
            include/gromacs/options/ioptionscontainer.h
            include/gromacs/options/ioptionscontainerwithsections.h
            include/gromacs/options/ivaluestore.h
            include/gromacs/options/optionfiletype.h
            include/gromacs/options/optionflags.h
            include/gromacs/options/options.h
            include/gromacs/options/timeunitmanager.h
)

if(GMX_INSTALL_LEGACY_API)
    install(TARGETS options FILE_SET public_headers DESTINATION include)
endif()

if (BUILD_TESTING)
    add_subdirectory(tests)
endif()

